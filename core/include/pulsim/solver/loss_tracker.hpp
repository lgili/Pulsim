#pragma once

// =============================================================================
// Pulsim — add-in-kernel-event-losses: the run-time loss tracker
// =============================================================================
//
// One object per run, built from the pool's loss ports. An engine calls
// three things, and nothing else:
//
//   inject(b)                    every solve of a step adds the heat
//                                 power owed for that step to its RHS
//                                 (current into the deposit node);
//   accept(t0, t1, x0, x1, mask) once per ACCEPTED step: reads the
//                                 commutations by the reading rule
//                                 (thermal::commutation_point), the
//                                 conduction energy, and queues the heat;
//   advance(h_next)              turns the queue into the power of the
//                                 next step (energy / h_next).
//
// A step that is rolled back or re-tried never reaches accept(), and
// inject() reads only what the PREVIOUS accepted step queued, so a
// retry injects the same power again: nothing is counted twice and
// nothing is lost. The heat of a step is a rectangular power over the
// step that follows it (design "Deposition"); the ledger moves it from
// pending to injected when that step is accepted. On trapezoidal steps
// the capacitor's history carries half of each step's injection into
// the next one, so the network receives E over two steps (h/2 + h/2);
// the sum over a run is exact, a restart (BE/SDIRK) step is within one
// step's heat.
//
// Variable-step engines (trbdf2) call accept_step() in place of accept():
// the step's quadrature uses the integrator's own stage values and
// weights, the heat owed is consumed in proportion to the committed
// length (a landing shorter than the attempt keeps the rest pending), and
// event() books a commutation from the engine's left / right limits; the
// accept_step() whose mask is the event's right side then starts its
// quadrature from the right limit, so the flip is not read twice.
// They call advance(h, history): the power changes at the step start, and
// every capacitor that carries the change gets the right limit of its
// current in the history (DECISIONS 17) — the stages and the error
// estimate read that slot, and the left limit made every step boundary a
// jump the estimate could not shrink (DECISIONS 16). trbdf2 also calls
// kick() at each step start: a commutation's energy is an impulse there,
// not a power over the step (update-3.0-follow-ups 13.23).
//
// impulses(result.reinit_records): the energy of an impulsive
// re-initialisation (a capacitor loop closed, a cut-set opened, by an
// ideal element) is dissipated by the element the record is booked to
// (`cause`): it joins that device's heat as E_impulse, in the step that
// carried it. The engine calls it after its reinit.record().
//
// Engines without these calls refuse a circuit with loss ports by name
// (`require_supported`, feature "device_losses").

#include "pulsim/events/step_hooks.hpp"   // PULSIM_HOOKS_NOINLINE
#include "pulsim/numeric/dense.hpp"
#include "pulsim/numeric/types.hpp"
#include "pulsim/pwl/device_pool.hpp"
#include "pulsim/pwl/device_readings.hpp"
#include "pulsim/pwl/history_state.hpp"
#include "pulsim/pwl/pwl_branch_law.hpp"
#include "pulsim/solver/unsupported.hpp"
#include "pulsim/stamping/branch_coord.hpp"
#include "pulsim/thermal/device_losses.hpp"
#include "pulsim/topology/graph.hpp"
#include "pulsim/topology/switch_state.hpp"

#include <algorithm>
#include <array>
#include <format>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace pulsim::solver {

/// Release group B: the lines a fixed step taken by the restart rule is
/// integrated on, as the stored result keeps them (the step's start right
/// limit `x_start`, and per event inside the step its left limit and the
/// start of the restart sub-step after it). A restart (sub)step's start is
/// the value that makes the line's trapezoid the integrator's own
/// quadrature, 2·w1·X1 + (2·w2 − 1)·X2 (SDIRK(2,2): w = (1 − γ, γ)): a
/// quantity linear in the state integrates exactly as the step did, a
/// product to second order. A stage 2 in another mode than stage 1 (each
/// device changing once over the step): X1 held over w1·h, then X2 (an
/// extra row at a + w1·h), the same
/// quadrature with each point a solved state in its own mode. Empty: the
/// step's ends only.
struct StepLines {
    static constexpr Size kMax = 9;
    // rows a step may hold: kMax, raised by a sub-stepped restart step (its pieces' rows)
    Size cap = kMax;
    bool start = false;
    Vector x_start;
    topology::SwitchStateMask m_start;
    Size n = 0;
    std::vector<Real> t;
    std::vector<Vector> left, right;
    std::vector<topology::SwitchStateMask> m_left, m_right;
    std::vector<bool> right_ok;
    // the run's bookkeeping (run_transient): stage 1 of the last restart
    // (sub)step, whether its stage 2 was the backward-Euler re-take, and
    // whether the step is representable (false: the dt-retry ladder)
    Vector x1;
    topology::SwitchStateMask m1, m_a;   // stage 1's mode, the (sub)step start's
    bool be_kept = false;
    bool ok = true;
    // the step (its end time) the lines belong to: run_transient resets
    // them at a step's first restart, not every step
    Real owner = -std::numeric_limits<Real>::infinity();
    // F-4-4, filled only for an in-loop recorder (a step sink): per history
    // entry, a capacitor's companion current at the start right limit and
    // at each event's two limits — at a restart start the same combination
    // of the stage currents as the state, 2·w1·i(X1) + (1 − 2·w1)·i(X2), so
    // a reading is KCL-consistent there and its trapezoid is the step's
    // charge; `v0` the capacitor voltages a restart (sub)step starts from
    std::vector<Real> c_start, v0;
    std::vector<std::vector<Real>> c_left, c_right;
    // the last restart (sub)step's end currents when its stage 1 was re-taken
    // from x0+ for the lines (an ideal element's jump): not the run's i_prev
    std::vector<Real> c_end;
    bool end_own = false;
    // the same for the stateful devices a recorder reads (pwl::stateful_line_currents'
    // order), filled only when the sink asks (StepHooks::wants_stateful_lines): `s1`
    // stage 1's currents, `s2` stage 2's (scratch), `s_*` / `rl_s*` as c_* / rl_c*
    std::vector<Real> s1, s2, s_start, rl_s, rl_s_start;
    std::vector<std::vector<Real>> s_left, s_right, rl_s_right;
    pwl::StatefulLineScratch st_scratch;
    // F-SB-1: the RIGHT LIMIT of an event as a state value, x(t_e+) (the
    // result's right_limit_* / inner_events), apart from the quadrature
    // starts above (x_start, right[]: the lines' business, never a limit).
    // `rl_*`: run_restart's scratch; `rl_start*`: at the step start, set
    // only where something happens; `rl_right*`: per inner event; `held`:
    // the mixed step's held-pieces row (quadrature, not an event).
    Vector rl_x, rl_start;
    topology::SwitchStateMask rl_m, rl_m_start;
    // rl_left / rl_start_left: a continuity point (a located V_f = 0
    // crossing alone): the row is the left value
    bool rl_ok = false, rl_start_ok = false, rl_left = false, rl_start_left = false;
    std::vector<Vector> rl_right;
    std::vector<topology::SwitchStateMask> rl_m_right;
    std::vector<bool> rl_right_ok, held;
    // the event at the row carries a recorded jump: the row is x(t_e+) BEFORE
    // the collapse the record reports; the regular part (the loss tracker's
    // edge reading) starts after it, at the lines' start
    bool rl_start_jump = false;
    std::vector<bool> rl_right_jump;
    // F-Z-13: per history entry, a capacitor's current at each rl_* row: the
    // companion current of the right limit's own ε solve (the post-jump
    // network's KCL at t_e+), not the quadrature's c_start / c_right
    std::vector<Real> rl_c, rl_c_start;
    std::vector<std::vector<Real>> rl_c_right;
    std::vector<bool> rl_left_right;   // rl_right[j] is the left (rl_left)
    // a Newton device's power at a synthetic start (x_start, right[j] when not a
    // solved state): the same combination of its stage POWERS, per tracked device
    // (LossTracker::newton_powers); p(combination) is no quadrature of a nonlinear law
    std::vector<Real> p_start;
    std::vector<std::vector<Real>> p_right;
    std::vector<bool> p_right_ok;
    bool p_start_ok = false;
    StepLines() { grow(kMax); }
    // every per-row store holds at least m rows (never shrinks: a run's rows are reused)
    void grow(Size m) {
        if (t.size() >= m) return;
        t.resize(m);
        left.resize(m);
        right.resize(m);
        m_left.resize(m);
        m_right.resize(m);
        right_ok.resize(m);
        c_left.resize(m);
        c_right.resize(m);
        s_left.resize(m);
        s_right.resize(m);
        rl_s_right.resize(m);
        rl_right.resize(m);
        rl_m_right.resize(m);
        rl_right_ok.resize(m);
        held.resize(m);
        rl_right_jump.resize(m);
        rl_c_right.resize(m);
        rl_left_right.resize(m);
        p_right.resize(m);
        p_right_ok.resize(m);
    }
    void clear() noexcept {
        start = false;
        p_start_ok = false;
        n = 0;
        end_own = false;
        rl_start_ok = false;
        rl_start_jump = false;
    }
    [[nodiscard]] bool empty() const noexcept { return !start && n == 0; }
};

/// The run of held rows (sub-step starts) after a line that starts at (ts, xs, ms), from
/// row `jn` on, folded into ONE start `out`: the start whose single line to the run's
/// arrival (the next non-held row's left, else the step end te / xe / me) integrates the
/// held lines' trapezoids exactly for a reading affine in the state under that mode.
/// Only when every point of the run is in mode `ms`. Returns the index past the run (`jn`:
/// nothing folded). The stored result has one quadrature start per stored interval, so the
/// post-run readers skipped such a run and started the line at the event's right limit: a
/// diode closing onto the capacitor across it read its pre-dump current (700 A) over the
/// whole dump (+1.1e-7 C per turn-on on a snubbed boost at dt 6.25 ns).
PULSIM_HOOKS_NOINLINE inline Size fold_held_lines(const StepLines& L, Real ts, const Vector& xs,
                                                  const topology::SwitchStateMask& ms, Size jn, Real te,
                                                  const Vector& xe, const topology::SwitchStateMask& me,
                                                  Vector& out) {
    Size je = jn;
    while (je < L.n && L.held[je]) ++je;
    if (je == jn) return jn;
    const bool inner = je < L.n;
    const Vector& xa = inner ? L.left[je] : xe;
    const Real ta = inner ? L.t[je] : te;
    if (!((inner ? L.m_left[je] : me) == ms) || !(ta > ts) || xa.size() != xs.size()) return jn;
    for (Size j = jn; j < je; ++j)
        if (!(L.m_left[j] == ms) || !((L.right_ok[j] ? L.m_right[j] : L.m_left[j]) == ms) ||
            L.left[j].size() != xs.size())
            return jn;
    Vector acc = Vector::Zero(xs.size());
    Real tp = ts;
    const Vector* xp = &xs;
    for (Size j = jn; j < je; ++j) {
        acc += (Real{0.5} * (L.t[j] - tp)) * (*xp + L.left[j]);
        tp = L.t[j];
        xp = L.right_ok[j] ? &L.right[j] : &L.left[j];
    }
    acc += (Real{0.5} * (ta - tp)) * (*xp + xa);
    out = (Real{2} / (ta - ts)) * acc - xa;
    return je;
}

class LossTracker {
public:
    LossTracker(const topology::Graph& graph, const pwl::DevicePool& pool,
                std::string_view engine) {
        if (engine != "pwl") {
            refuse_electrical_feedback(pool, engine);
        }
        const auto& specs = pool.device_losses();
        devs_.reserve(specs.size());
        for (const auto& s : specs) {
            Dev d;
            d.spec = s;
            if (s.electrical_feedback) any_feedback_ = true;
            d.branch = find_branch_(graph, s.device);
            if (d.branch < 0) {
                throw std::invalid_argument(std::format(
                    "device losses: '{}' is not a device of this circuit",
                    s.device));
            }
            using K = pwl::DevicePool::StoredKind;
            const auto k = pool.kind_of(d.branch);
            // a level-1 MOSFET / IGBT (no tail): its law's absorbed power Σ v·i at
            // each quadrature point (device_readings), electrical only: no mask
            // bit, so no commutation, tables or deposit (add-discontinuity-restart-rule,
            // Newton ramp: the IGBT's share of a cut was booked nowhere)
            d.newton = k == K::MosfetLevel1 || (k == K::IgbtLevel1 && !pool.igbt_has_tail(d.branch));
            if (d.newton) {
                if (s.e_on || s.e_off || s.v_on || !s.deposit_node().empty() ||
                    s.conduction != thermal::ConductionHeat::Electrical) {
                    throw std::invalid_argument(std::format(
                        "device losses: '{}' is a {} (Newton law): only its electrical "
                        "conduction energy is read (no E_on / E_off / V_on table, no "
                        "junction or heat node)", s.device, pwl::stored_kind_name(k)));
                }
                d.graph = &graph;
                d.pool = &pool;
                has_newton_ = true;
            } else if (k != K::Switch && k != K::Diode) {
                throw std::invalid_argument(std::format(
                    "device losses: '{}' is a {}, not a PWL switch or diode "
                    "or a level-1 MOSFET / IGBT without a tail",
                    s.device, pwl::stored_kind_name(k)));
            } else {
                d.law = pwl::PwlBranchLaw::of(graph, pool, d.branch);
                d.edge = {k == K::Switch, d.law.g_on, d.law.g_off};
                if (k == K::Diode) {
                    const auto& dp = pool.diode_params(d.branch);
                    d.v_th_margin = std::max(Real{0}, dp.V_th - dp.V_f);
                }
            }
            const auto& node_name = s.deposit_node();
            if (!node_name.empty()) {
                d.node = find_node_(graph, node_name);
                if (d.node < 0) {
                    throw std::invalid_argument(std::format(
                        "device losses: '{}' names thermal node '{}', which "
                        "is not a node of this circuit", s.device, node_name));
                }
                require_thermal_node_(graph, pool, s.device, node_name, d.node);
            }
            d.rec.device = s.device;
            d.rec.node = node_name;
            d.rec.has_e_on = static_cast<bool>(s.e_on);
            d.rec.has_e_off = static_cast<bool>(s.e_off);
            devs_.push_back(std::move(d));
        }
        bool deposits = false;
        for (const auto& d : devs_) deposits = deposits || d.node >= 0;
        if (deposits) classify_nodes_(graph, pool);
    }

    [[nodiscard]] bool active() const noexcept { return !devs_.empty(); }
    [[nodiscard]] bool has_newton() const noexcept { return has_newton_; }
    [[nodiscard]] bool has_electrical_feedback() const noexcept { return any_feedback_; }
    /// Per tracked device: a Newton device's c·p(xa) + (1 − c)·p(xb) (StepLines::p_start).
    void newton_powers(const Vector& xa, const Vector& xb, Real c, std::vector<Real>& out) const {
        out.assign(devs_.size(), Real{0});
        for (Size k = 0; k < devs_.size(); ++k) {
            if (devs_[k].newton) out[k] = c * v_of_(devs_[k], xa) + (Real{1} - c) * v_of_(devs_[k], xb);
        }
    }

    /// The state the run starts from and the mask it was stamped under.
    void begin(const Vector& x0, const topology::SwitchStateMask& m0,
               bool t_ref_ready = false) {
        for (auto& d : devs_) {
            d.on = on_(d, m0);
            d.v = v_of_(d, x0);
            d.i = i_of_(d, x0, d.on);
            if (d.node >= 0 && d.spec.closed_loop()) {
                d.x_tj = stamping::read_node_voltage(x0, d.node);
                if (d.spec.electrical_feedback) {
                    d.t_ref = d.x_tj;
                    d.t_ref_set = t_ref_ready;
                }
            }
        }
    }

    /// add-in-kernel-event-losses 4.1: after an accepted step ending at `t`,
    /// re-fit `(V_f, g_on)` from `V_on(i, Tj)` for every feedback-enabled
    /// device whose `|Tj - T_ref| > dT_refresh`, updating `pool`, `diodes`,
    /// and this tracker's `PwlBranchLaw`. Returns the branch IDs whose
    /// electrical parameters changed so the caller can refactor its cache.
    template <typename DiodeState>
    [[nodiscard]] std::vector<Index> refresh_electrical_feedback(
        Real t, pwl::DevicePool& pool, DiodeState& diodes) {
        std::vector<Index> changed;
        if (!any_feedback_) return changed;
        for (auto& d : devs_) {
            if (!d.spec.electrical_feedback || !d.spec.v_on) continue;
            if (!d.t_ref_set) {
                d.t_ref = d.x_tj;
                d.t_ref_set = true;
                continue;
            }
            if (!(std::abs(d.x_tj - d.t_ref) > d.spec.dT_refresh)) continue;
            const auto fit = thermal::fit_conduction_linear(
                *d.spec.v_on, d.x_tj, d.law.diode);
            d.t_ref = d.x_tj;
            ++d.rec.electrical_refreshes;
            d.rec.feedback_updates.push_back({t, fit.g_on, fit.v_f});
            d.law.g_on = fit.g_on;
            d.edge.g_on = fit.g_on;
            if (d.law.diode) {
                d.law.v_f = fit.v_f;
                const Real new_v_th = fit.v_f + d.v_th_margin;
                pool.update_diode_on_state(d.branch, fit.g_on, fit.v_f, new_v_th);
                diodes.update_on_state(d.branch, fit.g_on, fit.v_f, new_v_th);
            } else {
                pool.update_switch_g_on(d.branch, fit.g_on);
            }
            changed.push_back(d.branch);
        }
        return changed;
    }

    /// After `restore(...)` on a resumed run, apply the last refreshed
    /// `(g_on, V_f)` of each feedback-enabled device to the fresh run's
    /// `pool`, `diodes`, and `d.law`.
    template <typename DiodeState>
    [[nodiscard]] std::vector<Index> replay_feedback_state(
        pwl::DevicePool& pool, DiodeState& diodes) {
        std::vector<Index> changed;
        if (!any_feedback_) return changed;
        for (auto& d : devs_) {
            if (!d.spec.electrical_feedback || d.rec.feedback_updates.empty()) continue;
            const auto& u = d.rec.feedback_updates.back();
            d.law.g_on = u.g_on;
            d.edge.g_on = u.g_on;
            if (d.law.diode) {
                d.law.v_f = u.v_f;
                const Real new_v_th = u.v_f + d.v_th_margin;
                pool.update_diode_on_state(d.branch, u.g_on, u.v_f, new_v_th);
                diodes.update_on_state(d.branch, u.g_on, u.v_f, new_v_th);
            } else {
                pool.update_switch_g_on(d.branch, u.g_on);
            }
            changed.push_back(d.branch);
        }
        return changed;
    }

    /// Add the heat power owed for the step being solved: a current INTO
    /// the deposit node (the RHS sign of a current source leaving at it,
    /// sources/current_waveform_b_extra.hpp).
    /// `restart`: a restart (backward-Euler / SDIRK) stage of the fixed
    /// engine, which reads no stored capacitor current: it injects
    /// restart_power_ so the energy delivered stays exact (see there).
    void inject(Vector& b, bool restart = false) const {
        if (restart) [[unlikely]] {
            for (const auto& n : now_) b[n.node] -= restart_power_(n.node, n.e);
            for (const auto& s : left_) {
                if (!has_(now_, s.node)) b[s.node] -= restart_power_(s.node, Real{0});
            }
            return;
        }
        for (const auto& n : now_) b[n.node] -= n.e / h_now_;
        for (const auto& q : pred_) b[q.node] -= q.e;   // W (advance(h, hist) only)
    }

    /// One accepted step from (t0, x0) to (t1, x1) under `mask`. `lines`
    /// (a restart-rule step, StepLines): the conduction energy is the
    /// integral of its lines; the commutation is read on the step's ends.
    /// `restart`: the step's last commit was a restart (backward-Euler) one.
    /// trap_piece(a): the fixed engine's step solved and committed its first
    /// `a` trapezoidally and restarts after it (a split step); 0 resets.
    void trap_piece(Real a) noexcept { trap_ = a; }
    /// The fixed engine under the restart rule: accept() keeps left_ (carry_).
    void keep_carry(bool on) noexcept { keep_carry_ = on; }
    void accept(Real t0, Real t1, const Vector& x1,
                const topology::SwitchStateMask& mask,
                const StepLines* lines = nullptr, bool restart = false) {
        carry_(restart);
        if (lines != nullptr && !lines->empty()) {
            accept_lines_(t0, t1, x1, mask, *lines);
            return;
        }
        const Real h = t1 - t0;
        // the power of this step has reached the network
        for (const auto& n : now_) injected_.add(n.e);
        now_.clear();
        for (auto& d : devs_) {
            const bool on1 = on_(d, mask);
            const Real v1 = v_of_(d, x1);
            const Real i1 = i_of_(d, x1, on1);
            const Real tj0 = tj_of_(d);   // T_j(x⁻): before this step's state
            // Electrical dissipation of the step, as device_loss_summary
            // reads it (losses._branch_energy): one stamp over the step is
            // the exact integral of the product of its two lines; a step
            // that flips the stamp starts from a sample solved under the
            // other one, has no line, and keeps the trapezoid of the end
            // powers (the line product read a freewheel diode negative).
            const Real e_el = on1 == d.on
                ? h * (Real{2} * d.v * d.i + d.v * i1 + v1 * d.i +
                       Real{2} * v1 * i1) / Real{6}
                : h * (d.v * d.i + v1 * i1) / Real{2};
            d.e_el.add(e_el);
            Real heat = 0;
            if (d.spec.v_on) {
                // V_on(|i|, T_j)|i| on the on-state ends of the step,
                // trapezoidal; an OFF end carries no on-state current.
                const auto& c = *d.spec.v_on;
                const Real a = d.on ? c(std::abs(d.i), tj0) * std::abs(d.i) : 0;
                const Real tj1 = d.node >= 0 && d.spec.closed_loop()
                    ? stamping::read_node_voltage(x1, d.node) : tj0;
                const Real z = on1 ? c(std::abs(i1), tj1) * std::abs(i1) : 0;
                const Real e_t = h * (a + z) / Real{2};
                d.e_tab_last_ = e_t;
                d.e_tab.add(e_t);
                if (d.spec.conduction == thermal::ConductionHeat::Table) heat = e_t;
            }
            if (d.spec.conduction == thermal::ConductionHeat::Electrical) heat = e_el;
            d.last = {h, e_el, d.spec.v_on ? d.e_tab_last_ : Real{0}, false};
            if (d.dfr.valid) heat += book_deferred_(d, v1, i1);
            if (on1 != d.on) heat += book_(d, t0, on1, d.v, d.i, v1, i1, tj0);
            if (d.node >= 0) add_(queue_, d.node, heat);
            d.on = on1;
            d.v = v1;
            d.i = i1;
            d.x_tj = d.node >= 0 && d.spec.closed_loop()
                ? stamping::read_node_voltage(x1, d.node) : d.x_tj;
        }
    }

private:
    // ---- the restart rule's heat delivery (update-3.0-follow-ups 12.3) ----
    // The fixed engine's capacitors store the injected power S of their last
    // commit (left_ here). A trapezoidal piece of length a delivers
    // a/2·(S + P) and stores P; a restart (BE / SDIRK) piece reads no stored
    // current, so it delivers a·P' and stores P'. A step of h owed E = h·P,
    // trapezoidal over its first `a` (trap_, 0 when the step restarts) and
    // restarting after it, keeps delivered = booked − h/2·S (the trapezoid's
    // own carry) when a/2·(S + P) + (h − a)·P' = E + h/2·(S − P'), i.e.
    // P' = (P·(2h − a) + S·(h − a)) / (3h − 2a); a = 0: (2/3)(P + S/2). The
    // energy is then exact however trapezoidal and restart steps are chained.
    [[nodiscard]] Real restart_power_(Index node, Real e) const {
        const Real h = h_now_;
        const Real a = trap_;
        return ((e / h) * (Real{2} * h - a) + power_(left_, node) * (h - a)) /
               (Real{3} * h - Real{2} * a);
    }
    template <typename Heats>
    [[nodiscard]] static bool has_(const Heats& v, Index node) {
        for (const auto& q : v) {
            if (q.node == node) return true;
        }
        return false;
    }
    /// pwl's accept: left_ becomes the power the step's last commit stored
    /// (what inject gave its final stage).
    void carry_(bool restart) {
        if (!keep_carry_) return;
        carry_next_.clear();
        if (restart) {
            for (const auto& n : now_) add_(carry_next_, n.node, restart_power_(n.node, n.e));
            for (const auto& s : left_) {
                if (!has_(now_, s.node)) add_(carry_next_, s.node, restart_power_(s.node, Real{0}));
            }
        } else {
            for (const auto& n : now_) add_(carry_next_, n.node, n.e / h_now_);
        }
        left_.swap(carry_next_);
    }

    /// accept() over a step's lines: per line from (a) to (b), the line
    /// product under one stamp, the trapezoid of the end powers across a
    /// stamp change (the rule of accept()); V_on tables trapezoidal.
    void accept_lines_(Real t0, Real t1, const Vector& x1,
                       const topology::SwitchStateMask& mask, const StepLines& L) {
        const Real h = t1 - t0;
        for (const auto& n : now_) injected_.add(n.e);
        now_.clear();
        for (auto& d : devs_) {
            const bool on1 = on_(d, mask);
            const Real v1 = v_of_(d, x1);
            const Real i1 = i_of_(d, x1, on1);
            const Real tj0 = tj_of_(d);
            const bool closed = d.node >= 0 && d.spec.closed_loop();
            auto tj_at = [&](const Vector& x) {
                return closed ? stamping::read_node_voltage(x, d.node) : tj0;
            };
            Real e_el = 0, e_t = 0;
            auto line = [&](Real ha, Real va, Real ia, bool oa, Real tja,
                            Real vb, Real ib, bool ob, Real tjb) {
                e_el += oa == ob
                    ? ha * (Real{2} * va * ia + va * ib + vb * ia + Real{2} * vb * ib) / Real{6}
                    : ha * (va * ia + vb * ib) / Real{2};
                if (d.spec.v_on) {
                    const auto& c = *d.spec.v_on;
                    const Real a = oa ? c(std::abs(ia), tja) * std::abs(ia) : 0;
                    const Real z = ob ? c(std::abs(ib), tjb) * std::abs(ib) : 0;
                    e_t += ha * (a + z) / Real{2};
                }
            };
            // the first line's start: the step's right limit, else the last end
            Real ta = t0, va = d.v, ia = d.i, tja = tj0;
            bool oa = d.on;
            const Size di = static_cast<Size>(&d - devs_.data());
            if (L.start) {
                oa = on_(d, L.m_start);
                va = d.newton && L.p_start_ok ? L.p_start[di] : v_of_(d, L.x_start);
                ia = i_of_(d, L.x_start, oa);
                tja = tj_at(L.x_start);
            }
            for (Size j = 0; j < L.n; ++j) {
                const bool ol = on_(d, L.m_left[j]);
                const Real vl = v_of_(d, L.left[j]);
                const Real il = i_of_(d, L.left[j], ol);
                line(L.t[j] - ta, va, ia, oa, tja, vl, il, ol, tj_at(L.left[j]));
                ta = L.t[j];
                const Vector& xr = L.right_ok[j] ? L.right[j] : L.left[j];
                oa = on_(d, L.right_ok[j] ? L.m_right[j] : L.m_left[j]);
                va = d.newton && L.right_ok[j] && L.p_right_ok[j] ? L.p_right[j][di] : v_of_(d, xr);
                ia = i_of_(d, xr, oa);
                tja = tj_at(xr);
            }
            const Real tj1 = closed ? stamping::read_node_voltage(x1, d.node) : tj0;
            line(t1 - ta, va, ia, oa, tja, v1, i1, on1, tj1);
            d.e_el.add(e_el);
            Real heat = 0;
            if (d.spec.v_on) {
                d.e_tab_last_ = e_t;
                d.e_tab.add(e_t);
                if (d.spec.conduction == thermal::ConductionHeat::Table) heat = e_t;
            }
            if (d.spec.conduction == thermal::ConductionHeat::Electrical) heat = e_el;
            d.last = {h, e_el, d.spec.v_on ? d.e_tab_last_ : Real{0}, false};
            // the booking of accept() (soft edges, deferred impulsive re-booking)
            if (d.dfr.valid) heat += book_deferred_(d, v1, i1);
            if (on1 != d.on) {
                // the commutation's two sides as the stored result shows them
                // (device_loss_summary reads the right-limit rows): an edge the
                // restart took at the step's start has its post-edge side at that
                // right limit; one at an event inside the step, its pre-edge side
                // at the event's left limit and its post-edge side at its right
                // limit; else the step's ends
                Real vb = d.v, ib = d.i, vp = v1, ip = i1;
                const auto bit = static_cast<Size>(d.law.bit);
                // ONE definition: the stored rows are the state values x(t_e+)
                // (rl_*, F-SB-1), not the lines' quadrature starts; a
                // continuity point's row is the stored left (d.v, d.i). At a
                // recorded jump the regular part starts after the collapse: the
                // lines' start (the row there holds the pre-collapse state: a
                // clamp diode read 1e-8 A for the 0.167 A it picks up — review)
                if (L.rl_start_ok && !L.rl_start_jump && L.rl_m_start.get(bit) == on1) {
                    if (!L.rl_start_left) {
                        vp = v_of_(d, L.rl_start);
                        ip = i_of_(d, L.rl_start, on1);
                    } else {
                        vp = d.v;
                        ip = d.i;
                    }
                } else if (L.start && L.m_start.get(bit) == on1) {
                    vp = v_of_(d, L.x_start);
                    ip = i_of_(d, L.x_start, on1);
                } else {
                    for (Size j = 0; j < L.n; ++j) {
                        const bool rl = !L.held[j] && L.rl_right_ok[j] && !L.rl_right_jump[j];
                        const auto& mr = rl ? L.rl_m_right[j] : L.m_right[j];
                        if (!(rl || L.right_ok[j]) || mr.get(bit) != on1) continue;
                        const Vector& xr = rl ? L.rl_right[j] : L.right[j];
                        vb = v_of_(d, L.left[j]);
                        ib = i_of_(d, L.left[j], L.m_left[j].get(bit));
                        vp = v_of_(d, xr);
                        ip = i_of_(d, xr, on1);
                        break;
                    }
                }
                heat += book_(d, t0, on1, vb, ib, vp, ip, tj0);
            }
            if (d.node >= 0) add_(queue_, d.node, heat);
            d.on = on1;
            d.v = v1;
            d.i = i1;
            d.x_tj = closed ? stamping::read_node_voltage(x1, d.node) : d.x_tj;
        }
    }

public:
    /// Variable-step accept of [t0, t1] ending in x1 under `mask`. The
    /// quadrature of the conduction power is w0·p(start) + wg·p(xg) +
    /// w1·p(x1) (the integrator's stage weights, Σw = 1; xg may be null
    /// when wg = 0). The start is the last accepted end, or the right
    /// limit of an event() whose mask this step carries.
    /// `e_exact` (one per device, in set_device_losses order): the step's
    /// exact ∫v·i, which replaces the quadrature (the exact engine, whose
    /// impulses are at event instants: they never replace a step's energy).
    void accept_step(Real t0, Real t1, const Vector& x1,
                     const topology::SwitchStateMask& mask, const Vector* xg,
                     Real w0, Real wg, Real w1, const Real* e_exact = nullptr) {
        accept_step_<1>(t0, t1, x1, mask, {xg}, {wg}, w0, w1, e_exact);
    }
    /// The same with N interior points (ESDIRK4(3): the stages Y1..Y4 at
    /// weights b2..b5; w0 = b1 on the start, w1 = b6 on x1 = Y5).
    template <std::size_t N>
    void accept_step(Real t0, Real t1, const Vector& x1,
                     const topology::SwitchStateMask& mask,
                     const std::array<const Vector*, N>& xs,
                     const std::array<Real, N>& ws, Real w0, Real w1) {
        accept_step_<N>(t0, t1, x1, mask, xs, ws, w0, w1);
    }

private:
    template <std::size_t N>
    void accept_step_(Real t0, Real t1, const Vector& x1,
                      const topology::SwitchStateMask& mask,
                      const std::array<const Vector*, N>& xs,
                      const std::array<Real, N>& ws, Real w0, Real w1,
                      const Real* e_exact = nullptr) {
        const Real h = t1 - t0;
        // the history just committed holds this power (DECISIONS 17)
        slots_rewritten();
        // the predicted conduction power reached the network over h; the
        // step's own energy (queued below) owes only the difference
        for (const auto& q : pred_) {
            injected_.add(q.e * h);
            add_(queue_, q.node, -q.e * h);
        }
        // the power E/h_now_ reached the network over h of this step: a
        // committed step shorter than the attempt (a landing) keeps the rest,
        // at the same power until the next advance (no jump for the solves
        // between: the edge's probe)
        const Real frac = h >= h_now_ * (Real{1} - Real{1e-12}) ? Real{1} : h / h_now_;
        for (auto& n : now_) {
            const Real e = frac == Real{1} ? n.e : n.e * frac;
            injected_.add(e);
            n.e -= e;
        }
        if (frac == Real{1}) {
            now_.clear();
        } else if (!shares_.empty()) {
            h_now_ -= h;
        }
        for (std::size_t di = 0; di < devs_.size(); ++di) {
            auto& d = devs_[di];
            const bool on1 = on_(d, mask);
            if (d.rl_pending && t0 >= d.rl_t) {   // an unflipped device's right limit
                d.v = d.rl_v;
                d.i = d.rl_i;
                d.rl_pending = false;
            }
            if (d.ev_pending && t0 >= d.ev_t) {
                // the first step after an event: under its right side it
                // starts from the right limit; otherwise the event is stale
                if (on1 == d.ev_on) {
                    d.on = d.ev_on;
                    d.v = d.ev_v;
                    d.i = d.ev_i;
                } else {
                    // the engine never committed the event's right side (a
                    // cascade that undid it): take the booking back
                    unbook_(d);
                }
                d.ev_pending = false;
            }
            const Real v1 = v_of_(d, x1);
            const Real i1 = i_of_(d, x1, on1);
            const Real tj0 = tj_of_(d);
            const Real tj1 = d.node >= 0 && d.spec.closed_loop()
                ? stamping::read_node_voltage(x1, d.node) : tj0;
            Real e_el, e_t = 0;
            const bool same = on1 == d.on;
            // interior point k: (v, i, T_j) when it is read
            auto read_k = [&](std::size_t k, Real& vk, Real& ik, Real& tjk) {
                vk = 0, ik = 0, tjk = tj0;
                if (same && xs[k] != nullptr && ws[k] != Real{0}) {
                    vk = v_of_(d, *xs[k]);
                    ik = i_of_(d, *xs[k], on1);
                    if (d.node >= 0 && d.spec.closed_loop())
                        tjk = stamping::read_node_voltage(*xs[k], d.node);
                }
            };
            std::array<Real, N> vs{}, is{}, tjs{};
            for (std::size_t k = 0; k < N; ++k) read_k(k, vs[k], is[k], tjs[k]);
            if (e_exact != nullptr) {
                e_el = e_exact[di];
            } else if (same) {
                if constexpr (N == 1) {   // TR-BDF2 / SDIRK: one expression, as before
                    e_el = h * (w0 * d.v * d.i + ws[0] * vs[0] * is[0] + w1 * v1 * i1);
                } else {
                    Real s = w0 * d.v * d.i;
                    for (std::size_t k = 0; k < N; ++k) s += ws[k] * vs[k] * is[k];
                    e_el = h * (s + w1 * v1 * i1);
                }
            } else {
                e_el = h * (d.v * d.i + v1 * i1) / Real{2};
            }
            d.e_el.add(e_el);
            Real heat = 0;
            if (d.spec.v_on) {
                const auto& c = *d.spec.v_on;
                const Real a = d.on ? c(std::abs(d.i), tj0) * std::abs(d.i) : 0;
                const Real z = on1 ? c(std::abs(i1), tj1) * std::abs(i1) : 0;
                if (same) {
                    auto g_k = [&](std::size_t k) {
                        return on1 && ws[k] != Real{0}
                            ? c(std::abs(is[k]), tjs[k]) * std::abs(is[k]) : Real{0};
                    };
                    if constexpr (N == 1) {
                        const Real g = g_k(0);
                        e_t = h * (w0 * a + ws[0] * g + w1 * z);
                    } else {
                        Real s = w0 * a;
                        for (std::size_t k = 0; k < N; ++k) s += ws[k] * g_k(k);
                        e_t = h * (s + w1 * z);
                    }
                } else {
                    e_t = h * (a + z) / Real{2};
                }
                d.e_tab.add(e_t);
                if (d.spec.conduction == thermal::ConductionHeat::Table) heat = e_t;
            }
            if (d.spec.conduction == thermal::ConductionHeat::Electrical) heat = e_el;
            d.last = {h, e_el, e_t, e_exact != nullptr};
            // a flip no event() reported: the reading rule on the step's ends
            Real edge = 0;
            if (d.dfr.valid) edge += book_deferred_(d, v1, i1);
            if (!same) edge += book_(d, t0, on1, d.v, d.i, v1, i1, tj0);
            heat += edge;
            if (d.node >= 0) {
                add_(queue_, d.node, heat);
                if (edge != Real{0}) mark_edge_(d.node, edge);
            }
            d.on = on1;
            d.v = v1;
            d.i = i1;
            d.x_tj = tj1;
        }
    }

public:
    /// A commutation at t between the engine's left limit (x_l under m_l)
    /// and right limit (x_r under m_r): every tracked device whose bit
    /// differs is booked by the reading rule on the two limits.
    /// `projected`: x_r is a consistent state the engine projected (dsed),
    /// not a probe across the edge (trbdf2): an impulse at t re-books from it.
    void event(Real t, const Vector& x_l, const topology::SwitchStateMask& m_l,
               const Vector& x_r, const topology::SwitchStateMask& m_r,
               bool projected = false) {
        for (auto& d : devs_) {
            const bool on_l = on_(d, m_l), on_r = on_(d, m_r);
            if (on_l == on_r) {
                // not flipped, but its readings jump with the circuit's (an
                // off switch's v when its leg commutes): the next step starts
                // from the right limit, as the flipped devices' do (release D3:
                // the left limit at the step's start weight drifted 4e-5 of a
                // VSI's conduction energy once the edge's probe was no step)
                // Pending, not written now: at a diode landing the landing step
                // itself is booked after this call and must end on its left
                // limit (written at once, it started from the right limit: a
                // first-order error per landing, 1.4e-4 J on a rectifier's
                // off switch, review of the gate-edge merge).
                if (!(d.ev_pending && d.ev_t == t)) {
                    d.rl_pending = true;
                    d.rl_t = t;
                    d.rl_v = v_of_(d, x_r);
                    d.rl_i = i_of_(d, x_r, on_r);
                }
                continue;
            }
            // the same flip already booked at t (a stale left mask after a
            // landing, re-reported by the settle at a coincident gate edge)
            if (d.ev_pending && d.ev_t == t && d.ev_on == on_r) continue;
            const Real v_l = v_of_(d, x_l), i_l = i_of_(d, x_l, on_l);
            const Real v_r = v_of_(d, x_r), i_r = i_of_(d, x_r, on_r);
            const Real e = book_(d, t, on_r, v_l, i_l, v_r, i_r, tj_of_(d));
            d.bk.event = projected;
            if (d.node >= 0) {
                add_(queue_, d.node, e);
                mark_edge_(d.node, e);
            }
            d.ev_e = e;
            d.ev_pending = true;
            d.ev_t = t;
            d.ev_on = on_r;
            d.ev_v = v_r;
            d.ev_i = i_r;
        }
    }

    /// Book the energy of the re-initialisation records appended since the
    /// last call to the device each one names (`cause`), if it is tracked.
    template <typename Records>
    void impulses(const Records& recs) {
        for (; n_reinit_ < recs.size(); ++n_reinit_) {
            const auto& r = recs[n_reinit_];
            if constexpr (requires { r.share; }) {
                if (r.share) {   // dsed's split collapse: no edge; a negative share corrects conduction
                    for (auto& d : devs_) {
                        if (d.spec.device != r.cause) continue;
                        Real heat = r.dW;
                        if (r.dW > 0) d.e_imp.add(r.dW);
                        else {
                            d.e_el.add(r.dW);
                            if (d.spec.conduction != thermal::ConductionHeat::Electrical) heat = 0;
                        }
                        if (d.node >= 0 && heat != Real{0}) add_(queue_, d.node, heat);
                        break;
                    }
                    continue;
                }
            }
            if (!(r.dW > 0)) continue;
            if constexpr (requires { r.devices; }) {
                // the structure's other switches that flipped with it: their
                // edges are part of the jump too (its energy goes to cause)
                for (auto& d : devs_) {
                    if (d.spec.device == r.cause
                        || std::find(r.devices.begin(), r.devices.end(), d.spec.device)
                               == r.devices.end()) {
                        continue;
                    }
                    const Real e = impulsive_edge_(d, r.t);
                    if (d.node >= 0 && e != Real{0}) {
                        add_(queue_, d.node, e);
                        mark_edge_(d.node, e);
                    }
                }
            }
            for (auto& d : devs_) {
                if (d.spec.device != r.cause) continue;
                d.e_imp.add(r.dW);
                const Real e_edge = impulsive_edge_(d, r.t);
                if (d.node >= 0 && e_edge != Real{0}) mark_edge_(d.node, e_edge);
                Real heat = r.dW + e_edge;
                if (!d.last.replaced) {
                    // The step that carried the impulse conducts its end
                    // power only (device_loss_summary's pulse step): its
                    // v·i quadrature read the impulse's mean current
                    // against a voltage it collapsed, which is not a
                    // conduction loss (the capacitor loop read -38.6 µJ).
                    const Real el = d.last.h * d.v * d.i;
                    Real tab = 0;
                    if (d.spec.v_on && d.on) {
                        tab = d.last.h * (*d.spec.v_on)(std::abs(d.i), tj_of_(d)) * std::abs(d.i);
                    }
                    d.e_el.add(el - d.last.el);
                    if (d.spec.v_on) d.e_tab.add(tab - d.last.tab);
                    if (d.spec.conduction == thermal::ConductionHeat::Electrical) heat += el - d.last.el;
                    if (d.spec.conduction == thermal::ConductionHeat::Table) heat += tab - d.last.tab;
                    d.last.replaced = true;
                }
                if (d.node >= 0) add_(queue_, d.node, heat);
                break;
            }
        }
    }

    /// trbdf2 (update-3.0-follow-ups 13.23): the commutation energies booked since the last
    /// call reach the thermal network as impulses at the step start t, not as a power over
    /// the step that follows (whose length is the controller's: a 0.214 K pulse delivered
    /// over 2.65e-7 s or 7e-11 s after the same edge left T_j 5e-4 K apart). Per deposit node
    /// whose capacitor walk bind_ solved: its nodes jump by y·E (Kc·y = e_d, the charge split
    /// with every state held), each walk capacitor's voltage slot by its share of that, and
    /// its current slot by its share of the resistors' response to the jump (the right limit
    /// the trapezoidal stage reads). A node bind_ could not solve, or whose walk touches a
    /// switch or a diode, keeps the power over the next step. Called with the committed x and
    /// history at t, before advance(). x_also (the engine's other copy of the state at t, the
    /// edge probe's state) and x_row (the row stored at t) take the same jump on the network's
    /// nodes: an impulse's right limit is the network's value at t, and its peak.
    void kick(Vector& x, pwl::HistoryState& hist, Vector* x_also = nullptr, Vector* x_row = nullptr) {
        kicking_ = true;
        if (edge_q_.empty()) return;
        if (!bound_) bind_(hist);
        for (const auto& q : edge_q_) {
            if (q.e == Real{0}) continue;
            const Share* s = nullptr;
            for (const auto& sh : shares_) {
                if (sh.node == q.node && sh.kick_ok) s = &sh;
            }
            if (s == nullptr) continue;
            for (const auto& [n, y] : s->dv) {
                x[n] += y * q.e;
                if (x_also) (*x_also)[n] += y * q.e;
                if (x_row) (*x_row)[n] += y * q.e;
            }
            for (const auto& k : s->kc) {
                hist.add_to_v_prev(k.entry, k.dv * q.e);
                hist.add_to_i_prev(k.entry, k.di * q.e);
            }
            injected_.add(q.e);
            add_(queue_, q.node, -q.e);
        }
        edge_q_.clear();
    }

    /// A commutation's energy waits for kick().
    [[nodiscard]] bool kick_pending() const noexcept { return !edge_q_.empty(); }

    /// Every node kick() delivers an impulse at (bind_ reads only the circuit's structure).
    [[nodiscard]] std::vector<Index> kicked_nodes(const pwl::HistoryState& hist) {
        if (!bound_) bind_(hist);
        std::vector<Index> out;
        for (const auto& sh : shares_) if (sh.kick_ok) out.push_back(sh.node);
        return out;
    }

    /// Every node a device's heat is deposited at.
    [[nodiscard]] std::vector<Index> deposit_nodes() const {
        std::vector<Index> out;
        for (const auto& d : devs_) if (d.node >= 0) out.push_back(d.node);
        return out;
    }

    /// The heat queued since the last call, per deposit node, counted as
    /// injected now: an engine that delivers it itself (the exact engine: the
    /// conduction heat in closed form along the step, an event's energy as an
    /// impulse at its instant) takes it in place of advance() / inject().
    [[nodiscard]] std::vector<std::pair<Index, Real>> take_heat() {
        std::vector<std::pair<Index, Real>> out;
        // A tracker restored from another engine's snapshot (field 17) may
        // still owe the rest of a step's energy (now_) and hold a variable-step
        // engine's predicted conduction power (pred_). Neither is delivered
        // here by inject(): the owed energy goes out now, once, and the
        // prediction is dropped (accept_step would otherwise book it each step
        // and take it back out of the queue: heat lost). Empty on a run that
        // started on this engine.
        pred_.clear();
        for (const auto& n : now_) add_(queue_, n.node, n.e);   // one entry per node
        now_.clear();
        for (const auto& q : queue_) {
            if (q.e == Real{0}) continue;
            injected_.add(q.e);
            out.emplace_back(q.node, q.e);
        }
        queue_.clear();
        edge_q_.clear();
        return out;
    }

    /// The queued energy becomes the power of the next step, of length
    /// h_next. Called once per outer step; a second call before accept()
    /// (no step was accepted) keeps the power already owed.
    void advance(Real h_next) {
        h_now_ = h_next;
        // a resumed trbdf2 prediction is never booked by pwl's accept();
        // advance(h, hist) rebuilds it for the variable-step engines
        pred_.clear();
        for (const auto& q : queue_) {
            if (q.e == Real{0}) continue;
            add_(now_, q.node, q.e);
        }
        queue_.clear();
        edge_q_.clear();   // not kicked (pwl, or no kick call): delivered as power
    }

    /// advance() for the variable-step integrators (trbdf2's TR-BDF2,
    /// SDIRK restart and ESDIRK steps). The conduction power at the step
    /// start is delivered over the step, so a constant loss has no lag; and
    /// with `right_limit` (a step whose stages and estimate read the
    /// capacitors' stored current; NOT a restart, whose backward-Euler stages
    /// read none) the power's change at the step START, from the one the
    /// history was committed under (left_), goes into the capacitors' slots:
    /// each gets its share, the capacitors' response to a current step with
    /// every state held (DECISIONS 17). `hist` holds the last commit plus
    /// what an earlier attempt of this step added (a restart's snapshot /
    /// restore keeps it).
    void advance(Real h_next, pwl::HistoryState& hist, bool right_limit) {
        advance(h_next);
        if (!bound_) bind_(hist);
        if (shares_.empty()) return;   // no network it can correct: the old rule
        // the energy queue then owes only the step's departure from it
        pred_.clear();
        for (const auto& d : devs_) {
            // a network bind_ could not correct keeps the old rule
            if (d.node < 0 || !corrected_(d.node)) continue;
            const bool on = d.ev_pending ? d.ev_on : d.on;
            const Real v = d.ev_pending ? d.ev_v : d.rl_pending ? d.rl_v : d.v;
            const Real i = d.ev_pending ? d.ev_i : d.rl_pending ? d.rl_i : d.i;
            Real pw = 0;
            if (d.spec.conduction == thermal::ConductionHeat::Electrical) {
                pw = v * i;
            } else if (d.spec.v_on && on) {
                pw = (*d.spec.v_on)(std::abs(i), tj_of_(d)) * std::abs(i);
            }
            if (pw != Real{0}) add_(pred_, d.node, pw);
        }
        if (!right_limit || !left_known_) return;
        for (auto& s : shares_) {
            const Real dj = power_(pred_, s.node) + power_(now_, s.node) / h_now_
                - power_(left_, s.node);
            for (auto& m : s.members) {
                const Real d = m.share * dj;
                hist.add_to_i_prev(m.entry, d - m.applied);
                m.applied = d;
            }
        }
    }

    /// The engine replaced the capacitors' stored currents without a commit
    /// (a slots-only refresh from a probe solved under the power owed now).
    void slots_rewritten() {
        left_.clear();
        left_known_ = true;
        if (bound_ && shares_.empty()) return;   // nothing to correct
        for (const auto& n : now_) add_(left_, n.node, n.e / h_now_);
        for (const auto& q : pred_) add_(left_, q.node, q.e);
        for (auto& s : shares_) {
            for (auto& m : s.members) m.applied = 0;
        }
    }

    /// Take this attempt's share back out of the history (the run ends on
    /// an attempt that was not committed, a final sliver: the snapshot must
    /// hold the committed slots, which a resume corrects again).
    void retract(pwl::HistoryState& hist) {
        retracted(hist);
        for (auto& s : shares_) {
            for (auto& m : s.members) m.applied = 0;
        }
    }
    /// `hist` (a copy of the history) without this attempt's share.
    void retracted(pwl::HistoryState& hist) const {
        for (const auto& s : shares_) {
            for (const auto& m : s.members) hist.add_to_i_prev(m.entry, -m.applied);
        }
    }

private:
    // ---- DECISIONS 17: the capacitors' share of a step of heat power ----
    [[nodiscard]] bool corrected_(Index node) const noexcept {
        for (const auto& s : shares_) {
            if (s.node == node) return true;
        }
        return false;
    }
    struct Member {
        Size entry;          // index in HistoryState::entries()
        Real share;          // its current per ampere into the deposit node
        Real applied = 0;    // what advance() added to its i_prev since the commit
    };
    struct KickCap {
        Size entry;   // a walk capacitor (HistoryState index)
        Real dv;      // its voltage jump per joule into the deposit node
        Real di;      // its current slot's jump per joule (the resistors' response)
    };
    struct Share {
        Index node;
        std::vector<Member> members;
        bool kick_ok = false;                     // kick() may deliver an impulse here
        std::vector<std::pair<Index, Real>> dv = {};   // walk node, its jump per joule
        std::vector<KickCap> kc = {};
    };
    template <typename Heats>
    static Real power_(const Heats& v, Index node) {
        for (const auto& q : v) {
            if (q.node == node) return q.e;
        }
        return 0;
    }
    /// A node is FIXED when an independent voltage source ties it to ground
    /// or to a fixed node (its voltage does not answer a current step); it is
    /// PLAIN when every element on it is a resistor, capacitor, inductor, PWL
    /// switch / diode, current source or such a source.
    void classify_nodes_(const topology::Graph& g, const pwl::DevicePool& pool) {
        using K = pwl::DevicePool::StoredKind;
        const auto nn = static_cast<Size>(g.num_nodes());
        fixed_.assign(nn, 0);
        plain_.assign(nn, 1);
        auto vsrc = [](K k) {
            return k == K::VoltageSource || k == K::PWMVoltageSource ||
                   k == K::SineVoltageSource || k == K::PulseVoltageSource;
        };
        auto is_fixed = [&](Index n) { return n < 0 || fixed_[static_cast<Size>(n)] != 0; };
        for (bool grew = true; grew;) {
            grew = false;
            for (Index b = 0; b < g.num_branches(); ++b) {
                if (!pool.is_registered(b) || !vsrc(pool.kind_of(b))) continue;
                const auto& br = g.branch(b);
                for (const auto [n, o] : {std::pair{br.from, br.to}, std::pair{br.to, br.from}}) {
                    if (n >= 0 && !is_fixed(n) && is_fixed(o)) {
                        fixed_[static_cast<Size>(n)] = 1;
                        grew = true;
                    }
                }
            }
        }
        sw_node_.assign(nn, 0);
        for (Index b = 0; b < g.num_branches(); ++b) {
            if (!pool.is_registered(b)) continue;
            const auto& br = g.branch(b);
            if (pool.kind_of(b) == K::Resistor) {
                res_.push_back({br.from, br.to, pool.resistor_params(b).G});
            } else if (pool.kind_of(b) == K::Switch || pool.kind_of(b) == K::Diode) {
                for (const Index n : {br.from, br.to}) {
                    if (n >= 0) sw_node_[static_cast<Size>(n)] = 1;
                }
            }
        }
        for (Index n = 0; n < g.num_nodes(); ++n) {
            for (const Index b : g.branches_of(n)) {
                // shortcut: a branch outside the pool counts as plain; mark it
                // not plain if a controlled source ever sits on a thermal node
                if (!pool.is_registered(b)) continue;
                const auto k = pool.kind_of(b);
                const bool ok = k == K::Resistor || k == K::Capacitor ||
                    k == K::Inductor || k == K::Switch || k == K::Diode ||
                    k == K::CurrentSource || k == K::SineCurrentSource ||
                    k == K::PulseCurrentSource || k == K::PwlCurrentSource ||
                    (vsrc(k) && is_fixed(n));
                if (!ok) plain_[static_cast<Size>(n)] = 0;
            }
        }
    }
    /// For each deposit node d: the capacitors reached from d through
    /// capacitors (fixed nodes end the walk) and Kc·y = e_d, Kc the
    /// capacitance matrix of those nodes; capacitor k's share is
    /// C_k·(y_from − y_to). Skipped (no correction, the old left limit) when
    /// a node of the walk is not plain, the walk never reaches a fixed node
    /// (Kc singular) or it spans more than 256 nodes.
    void bind_(const pwl::HistoryState& hist) {
        bound_ = true;
        if (fixed_.empty()) return;
        using K = pwl::DevicePool::StoredKind;
        const auto& es = hist.entries();
        auto fixed = [&](Index n) { return n < 0 || fixed_[static_cast<Size>(n)] != 0; };
        std::vector<Index> done;
        for (const auto& dv : devs_) {
            if (dv.node < 0 || std::find(done.begin(), done.end(), dv.node) != done.end()) continue;
            done.push_back(dv.node);
            if (fixed(dv.node)) continue;
            std::vector<Index> nodes{dv.node};
            bool ok = true;
            for (std::size_t q = 0; q < nodes.size() && ok; ++q) {
                ok = plain_[static_cast<Size>(nodes[q])] != 0 && nodes.size() <= 256;
                for (const auto& e : es) {
                    if (e.kind != K::Capacitor) continue;
                    const Index o = e.from == nodes[q] ? e.to : e.to == nodes[q] ? e.from : -2;
                    if (o == -2 || fixed(o)) continue;
                    if (std::find(nodes.begin(), nodes.end(), o) == nodes.end()) nodes.push_back(o);
                }
            }
            if (!ok) continue;
            const auto pos = [&](Index n) -> Index {
                if (fixed(n)) return -1;
                return static_cast<Index>(std::find(nodes.begin(), nodes.end(), n) - nodes.begin());
            };
            const auto m = static_cast<Index>(nodes.size());
            DenseMatrix kc = DenseMatrix::Zero(m, m);
            std::vector<Size> caps;
            for (Size k = 0; k < es.size(); ++k) {
                const auto& e = es[k];
                if (e.kind != K::Capacitor) continue;
                const Index a = pos(e.from), b = pos(e.to);
                if ((a < 0 && b < 0) || a == m || b == m) continue;   // outside the walk
                caps.push_back(k);
                if (a >= 0) kc(a, a) += e.C_or_L;
                if (b >= 0) kc(b, b) += e.C_or_L;
                if (a >= 0 && b >= 0) {
                    kc(a, b) -= e.C_or_L;
                    kc(b, a) -= e.C_or_L;
                }
            }
            const Eigen::FullPivLU<DenseMatrix> lu(kc);
            if (!lu.isInvertible()) continue;
            Vector rhs = Vector::Zero(m);
            rhs[0] = 1;   // nodes[0] is the deposit node
            const Vector y = lu.solve(rhs);
            Share s{dv.node, {}};
            for (const Size k : caps) {
                const Index a = pos(es[k].from), b = pos(es[k].to);
                const Real share = es[k].C_or_L * ((a >= 0 ? y[a] : 0) - (b >= 0 ? y[b] : 0));
                if (share != Real{0}) s.members.push_back({k, share, 0});
            }
            // kick(): the walk's jump y per joule, and the current its resistors then carry
            // out of each walk node (a neighbour outside the walk holds), taken back by the
            // capacitors as a current step with every state held (Kc·z = -ΔI)
            s.kick_ok = true;
            Vector di = Vector::Zero(m);
            for (const auto& r : res_) {
                const Index a = pos(r.from), b = pos(r.to);
                const Real ya = a >= 0 && a < m ? y[a] : 0, yb = b >= 0 && b < m ? y[b] : 0;
                // shortcut: a resistor from the walk to a node that is neither in it nor
                // fixed would move that node's capacitors' slots too; such a node keeps the
                // power (a Cauer ladder's second stage), extend when one needs the impulse
                if ((a == m && b >= 0 && b < m) || (b == m && a >= 0 && a < m)) s.kick_ok = false;
                if (a >= 0 && a < m) di[a] += r.g * (ya - yb);
                if (b >= 0 && b < m) di[b] += r.g * (yb - ya);
            }
            for (Index q = 0; q < m; ++q) {
                if (sw_node_[static_cast<Size>(nodes[static_cast<Size>(q)])]) s.kick_ok = false;
                s.dv.emplace_back(nodes[static_cast<Size>(q)], y[q]);
            }
            const Vector z = lu.solve(-di);
            for (const Size k : caps) {
                const Index a = pos(es[k].from), b = pos(es[k].to);
                s.kc.push_back({k, (a >= 0 ? y[a] : 0) - (b >= 0 ? y[b] : 0),
                                es[k].C_or_L * ((a >= 0 ? z[a] : 0) - (b >= 0 ? z[b] : 0))});
            }
            shares_.push_back(std::move(s));
        }
    }

    struct Dev {
        thermal::DeviceLossSpec spec;   // a copy: the pool may grow mid-run
        Index branch = -1, node = -1;
        pwl::PwlBranchLaw law;   // v and i under the stamped mode (one law)
        bool newton = false;     // a level-1 MOSFET / IGBT: power from its law (v_of_)
        const topology::Graph* graph = nullptr;
        const pwl::DevicePool* pool = nullptr;
        thermal::EdgeLaw edge;   // commutation_point's soft edges
        bool on = false;     // state at the last accepted step
        Real v = 0, i = 0;   // device voltage / current there
        Real x_tj = 0;       // junction temperature there (closed loop)
        thermal::CompensatedSum e_on, e_off, e_el, e_tab, e_imp;
        thermal::DeviceLossRecord rec;
        // the last accepted step's length and conduction energies (an
        // impulse booked to the device replaces them by its end power)
        struct Last {
            Real h = 0, el = 0, tab = 0;
            bool replaced = true;
        } last;
        Real e_tab_last_ = 0;
        // an event() whose right limit the next accept_step() starts from
        bool ev_pending = false, ev_on = false;
        Real ev_t = 0, ev_v = 0, ev_i = 0, ev_e = 0;
        // an unflipped device's right-limit reading at an event (no booking)
        bool rl_pending = false;
        Real rl_t = 0, rl_v = 0, rl_i = 0;
        // the last booking's readings (an impulse at its instant re-books it)
        struct Booked {
            bool valid = false, on = false, event = false, impulsive = false;
            Real t = 0, v0 = 0, i0 = 0, tj = 0, e = 0;
        } bk;
        Booked dfr;   // an impulsive edge to re-book at the next accepted state
        // online electrical feedback (task 4.1)
        Real t_ref = 0;
        bool t_ref_set = false;
        Real v_th_margin = 0;   // diode max(0, V_th_init - V_f_init)
    };

    /// Undo the pending event's booking (its record, ledger and heat).
    void unbook_(Dev& d) {
        d.bk.valid = false;
        if (!d.rec.events.empty()) d.rec.events.pop_back();
        (d.ev_on ? d.e_on : d.e_off).add(-d.ev_e);
        --(d.ev_on ? d.rec.n_on : d.rec.n_off);
        if (d.node >= 0 && d.ev_e != Real{0}) {
            add_(queue_, d.node, -d.ev_e);
            mark_edge_(d.node, -d.ev_e);
        }
    }

    /// One commutation of `d` by the reading rule: record, ledger, energy.
    Real book_(Dev& d, Real t, bool on1, Real v0, Real i0, Real v1, Real i1,
               Real tj, bool impulsive = false) {
        const auto pt = thermal::commutation_point(on1, v0, i0, v1, i1, d.edge, impulsive);
        if (!std::isfinite(pt.v) || !std::isfinite(pt.i)) {
            throw std::runtime_error(std::format(
                "device losses: '{}' has a non-finite commutation point at t = {} "
                "(v = {}, i = {})", d.spec.device, t, pt.v, pt.i));
        }
        const auto& tab = on1 ? d.spec.e_on : d.spec.e_off;
        const Real e = tab && !pt.soft ? (*tab)(pt.v, pt.i, tj) : Real{0};
        d.rec.events.push_back({t, on1, pt.v, pt.i, tj, e});
        (on1 ? d.e_on : d.e_off).add(e);
        ++(on1 ? d.rec.n_on : d.rec.n_off);
        d.bk = {true, on1, false, impulsive, t, v0, i0, tj, e};
        return e;
    }

    /// An impulse of `d` at t: an edge booked at t is not a commutation of
    /// load current (thermal::commutation_point). Taken back; an event's
    /// projected right limit is regular and re-books it now, a step's end
    /// (pwl / trbdf2: the step that carried the jump) is not: the next
    /// accepted state does. Returns the change of the queued heat.
    Real impulsive_edge_(Dev& d, Real t) {
        if (!d.bk.valid || d.bk.impulsive || d.bk.t != t) return 0;
        const auto b = d.bk;
        d.rec.events.pop_back();
        (b.on ? d.e_on : d.e_off).add(-b.e);
        --(b.on ? d.rec.n_on : d.rec.n_off);
        d.bk.valid = false;
        if (!b.event) {
            d.dfr = b;
            return -b.e;
        }
        const Real e = book_(d, t, b.on, b.v0, b.i0, d.ev_v, d.ev_i, b.tj, true);
        d.bk.event = true;
        if (d.ev_pending && d.ev_t == t) d.ev_e = e;
        return e - b.e;
    }

    /// A deferred impulsive edge whose next accepted state never came (the
    /// run or the snapshot ends on the jump's step, whose end carries the
    /// jump): no regular post-jump reading exists, both sides are read
    /// before the edge (a turn-on: the blocked v and the device's own
    /// off-state current).
    void settle_deferred_() {
        for (auto& d : devs_) {
            if (!d.dfr.valid) continue;
            const Real e = book_deferred_(d, d.dfr.v0, d.dfr.i0);
            if (d.node >= 0) add_(queue_, d.node, e);
        }
    }

    /// The edge impulsive_edge_ deferred, read at this accepted state.
    Real book_deferred_(Dev& d, Real v1, Real i1) {
        const auto b = d.dfr;
        d.dfr.valid = false;
        return book_(d, b.t, b.on, b.v0, b.i0, v1, i1, b.tj, true);
    }
    struct Heat {
        Index node;
        Real e;   // J
    };

    // a Newton device: v reads its absorbed power and i = 1, so every quadrature
    // of v·i above (line products, stage weights) is that of the power
    [[nodiscard]] static Real v_of_(const Dev& d, const Vector& x) {
        if (d.newton) [[unlikely]] {
            pwl::DeviceReading r;
            return pwl::static_reading(*d.graph, *d.pool, x, d.branch, r) ? r.power : Real{0};
        }
        return d.law.v(x);
    }
    [[nodiscard]] static Real i_of_(const Dev& d, const Vector& x, bool on) {
        return d.newton ? Real{1} : d.law.i(x, on);
    }
    // the stamped mode's bit (a Newton device has none: always on)
    [[nodiscard]] static bool on_(const Dev& d, const topology::SwitchStateMask& m) {
        return d.newton || m.get(static_cast<Size>(d.law.bit));
    }
    [[nodiscard]] static Real tj_of_(const Dev& d) {
        return d.spec.closed_loop() ? d.x_tj : d.spec.tj;
    }
    static void add_(std::vector<Heat>& v, Index node, Real e) {
        for (auto& q : v) {
            if (q.node == node) {
                q.e += e;
                return;
            }
        }
        v.push_back({node, e});
    }

    static Index find_branch_(const topology::Graph& g, std::string_view name) {
        for (Index b = 0; b < g.num_branches(); ++b) {
            if (g.branch_name(b) == name) return b;
        }
        return -1;
    }
    static Index find_node_(const topology::Graph& g, std::string_view name) {
        for (Index n = 0; n < g.num_nodes(); ++n) {
            if (g.node(n).name == name) return n;
        }
        return -1;
    }
    /// The deposit node must absorb an impulse: a capacitor on it, and
    /// no voltage source holding it (the heat would leave through it).
    static void require_thermal_node_(const topology::Graph& g,
                                      const pwl::DevicePool& pool,
                                      std::string_view dev,
                                      std::string_view node_name, Index node) {
        using K = pwl::DevicePool::StoredKind;
        bool cap = false;
        for (const Index b : g.branches_of(node)) {
            if (!pool.is_registered(b)) continue;
            const auto k = pool.kind_of(b);
            if (k == K::VoltageSource || k == K::PWMVoltageSource ||
                k == K::SineVoltageSource || k == K::PulseVoltageSource ||
                k == K::VCVS || k == K::CCVS) {
                throw std::invalid_argument(std::format(
                    "device losses: '{}' deposits its heat into node '{}', "
                    "which voltage source '{}' holds: the heat would leave "
                    "through the source and the temperature would not move. "
                    "Deposit into the junction node of the thermal network.",
                    dev, node_name, g.branch_name(b)));
            }
            cap = cap || k == K::Capacitor;
        }
        if (cap) return;
        throw std::invalid_argument(std::format(
            "device losses: '{}' deposits its heat into node '{}', which has "
            "no thermal capacitance (no capacitor on it): its temperature rise "
            "would depend on the step size. Give the junction a capacitor "
            "(a Cauer or Foster stage).", dev, node_name));
    }

    std::vector<Dev> devs_;
    bool has_newton_ = false;
    std::vector<Heat> queue_, now_;   // energy owed next step / this step
    std::vector<Heat> left_;          // power (W) the last commit was solved under
    std::vector<Heat> carry_next_;    // carry_'s scratch
    Real trap_ = 0;                   // trap_piece: the step's trapezoidal start (pwl)
    bool keep_carry_ = false;         // keep_carry: pwl under the restart rule
    std::vector<Heat> pred_;          // conduction power (W) delivered over this step
    std::vector<Share> shares_;       // per deposit node (bound on the first advance(h, hist))
    std::vector<char> fixed_, plain_; // per node (empty: no deposit node)
    std::vector<char> sw_node_;       // per node: a switch or diode ends there
    struct Res { Index from, to; Real g; };
    std::vector<Res> res_;            // every resistor (kick(): the walk's response)
    std::vector<Heat> edge_q_;        // the commutation part of queue_ (kick())
    bool kicking_ = false;            // an engine calls kick() (trbdf2): mark the edges
    void mark_edge_(Index node, Real e) {
        if (kicking_) add_(edge_q_, node, e);
    }
    bool bound_ = false;
    bool left_known_ = true;          // false after a version-1 resume, until a commit
    bool any_feedback_ = false;       // any device has electrical_feedback=true
    Real h_now_ = 1;
    thermal::CompensatedSum injected_;
    std::size_t n_reinit_ = 0;   // reinit records already booked

public:
    /// The run state as a flat vector (SolverSnapshot::loss_state): the
    /// pending heat, the ledgers, each device's last accepted reading and
    /// its events. A resume restores it in place of begin(), so the
    /// resumed run's records and junction heat continue the first run's.
    [[nodiscard]] std::vector<Real> save() {
        settle_deferred_();
        // version 2 adds left_ and pred_ (two more lists), written only when
        // they hold something (pwl fills left_ only under the restart rule);
        // version 3 adds per-device electrical feedback state (t_ref,
        // t_ref_set, electrical_refreshes, feedback_updates); version 4 is
        // version 3 plus kick()'s edge energies not yet delivered (a list at the
        // end), written only when there are some.
        const bool v4 = !edge_q_.empty();
        const bool v3 = v4 || any_feedback_;
        const bool v2 = v3 || !left_.empty() || !pred_.empty();
        std::vector<Real> o{v4 ? Real{4} : v3 ? Real{3} : v2 ? Real{2} : Real{1},
                            static_cast<Real>(devs_.size()), h_now_,
                            injected_.s, injected_.c};
        for (const auto* v : {&queue_, &now_, &left_, &pred_}) {
            if (v == &left_ && !v2) break;
            o.push_back(static_cast<Real>(v->size()));
            for (const auto& q : *v) {
                o.push_back(static_cast<Real>(q.node));
                o.push_back(q.e);
            }
        }
        for (const auto& d : devs_) {
            // a pending right limit is the reading the resumed step starts from
            o.insert(o.end(), {Real(d.on), d.rl_pending ? d.rl_v : d.v,
                               d.rl_pending ? d.rl_i : d.i, d.x_tj, Real(d.ev_pending),
                               Real(d.ev_on), d.ev_t, d.ev_v, d.ev_i, d.ev_e});
            for (const auto* c : {&d.e_on, &d.e_off, &d.e_el, &d.e_tab, &d.e_imp}) {
                o.push_back(c->s);
                o.push_back(c->c);
            }
            o.push_back(static_cast<Real>(d.rec.n_on));
            o.push_back(static_cast<Real>(d.rec.n_off));
            o.push_back(static_cast<Real>(d.rec.events.size()));
            for (const auto& e : d.rec.events) {
                o.insert(o.end(), {e.t, Real(e.turn_on), e.v, e.i, e.tj, e.e});
            }
            if (v3) {
                o.push_back(d.t_ref);
                o.push_back(Real(d.t_ref_set));
                o.push_back(static_cast<Real>(d.rec.electrical_refreshes));
                o.push_back(static_cast<Real>(d.rec.feedback_updates.size()));
                for (const auto& u : d.rec.feedback_updates) {
                    o.insert(o.end(), {u.t, u.g_on, u.v_f});
                }
            }
        }
        if (v4) {
            o.push_back(static_cast<Real>(edge_q_.size()));
            for (const auto& q : edge_q_) {
                o.push_back(static_cast<Real>(q.node));
                o.push_back(q.e);
            }
        }
        return o;
    }

    void restore(const std::vector<Real>& s) {
        std::size_t k = 0;
        auto next = [&]() {
            if (k >= s.size()) {
                throw std::invalid_argument(
                    "device losses: the snapshot's loss state is truncated");
            }
            return s[k++];
        };
        auto count = [&]() { return static_cast<std::size_t>(next()); };
        const Real version = next();
        if ((version != Real{1} && version != Real{2} && version != Real{3} &&
             version != Real{4}) ||
            count() != devs_.size()) {
            throw std::invalid_argument(
                "device losses: the snapshot's loss state is for another set "
                "of loss ports (set_device_losses) than this circuit's");
        }
        h_now_ = next();
        injected_.s = next();
        injected_.c = next();
        left_.clear();
        pred_.clear();
        // a version-1 state does not say which power its slots hold
        left_known_ = version >= Real{2};
        for (auto* v : {&queue_, &now_, &left_, &pred_}) {
            if (v == &left_ && version == Real{1}) break;
            v->clear();
            for (std::size_t n = count(); n > 0; --n) {
                const auto node = static_cast<Index>(next());
                v->push_back({node, next()});
            }
        }
        for (auto& d : devs_) {
            d.on = next() != 0;
            d.v = next();
            d.i = next();
            d.x_tj = next();
            d.ev_pending = next() != 0;
            d.ev_on = next() != 0;
            d.ev_t = next();
            d.ev_v = next();
            d.ev_i = next();
            d.ev_e = next();
            for (auto* c : {&d.e_on, &d.e_off, &d.e_el, &d.e_tab, &d.e_imp}) {
                c->s = next();
                c->c = next();
            }
            d.rec.n_on = count();
            d.rec.n_off = count();
            d.rec.events.clear();
            for (std::size_t n = count(); n > 0; --n) {
                thermal::LossEvent e;
                e.t = next();
                e.turn_on = next() != 0;
                e.v = next();
                e.i = next();
                e.tj = next();
                e.e = next();
                d.rec.events.push_back(e);
            }
            if (version >= Real{3}) {
                d.t_ref = next();
                d.t_ref_set = next() != 0;
                d.rec.electrical_refreshes = count();
                d.rec.feedback_updates.clear();
                for (std::size_t n = count(); n > 0; --n) {
                    thermal::FeedbackUpdate u;
                    u.t = next();
                    u.g_on = next();
                    u.v_f = next();
                    d.rec.feedback_updates.push_back(u);
                }
            } else {
                d.t_ref = d.x_tj;
                d.t_ref_set = true;
                d.rec.electrical_refreshes = 0;
                d.rec.feedback_updates.clear();
            }
        }
        edge_q_.clear();
        if (version == Real{4}) {
            kicking_ = true;
            for (std::size_t n = count(); n > 0; --n) {
                const auto node = static_cast<Index>(next());
                edge_q_.push_back({node, next()});
            }
        }
        if (k != s.size()) {
            throw std::invalid_argument(
                "device losses: the snapshot's loss state has trailing values");
        }
        n_reinit_ = 0;   // a resumed result's reinit_records start empty
    }

    /// Move the records into a result.
    template <typename Result>
    void write(Result& out, Real t_end = std::numeric_limits<Real>::infinity()) {
        settle_deferred_();
        out.device_losses.clear();
        // queued, or owed to a step that was not accepted (an abort)
        Real pending = 0;
        for (const auto& q : queue_) pending += q.e;
        for (const auto& n : now_) pending += n.e;
        for (const auto& d : devs_) {
            auto r = d.rec;
            auto e_on = d.e_on, e_off = d.e_off;
            // The half-open window [t_start, t_end): an edge booked AT t_end
            // (landed there) belongs to the run that starts at it. It stays
            // in the state (save() ran first), so a resume reports it.
            while (!r.events.empty() && !(r.events.back().t < t_end)) {
                const auto& ev = r.events.back();
                (ev.turn_on ? e_on : e_off).add(-ev.e);
                --(ev.turn_on ? r.n_on : r.n_off);
                if (d.node >= 0) pending -= ev.e;
                r.events.pop_back();
            }
            r.E_on = e_on.value();
            r.E_off = e_off.value();
            r.E_cond_electrical = d.e_el.value();
            r.E_cond_table = d.e_tab.value();
            r.E_impulse = d.e_imp.value();
            out.device_losses.push_back(std::move(r));
        }
        out.heat_injected = injected_.value();
        out.heat_pending = pending;
    }
};

}  // namespace pulsim::solver
