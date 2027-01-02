#pragma once

// =============================================================================
// Pulsim — Layer 4 V1: HistoryState (per-step trap-companion history)
// =============================================================================
//
// `pulsim-v2-trapezoidal-companion` Phase 5.
//
// Owns the previous-step (v, i) of every dynamic device
// (Capacitor or Inductor) in the circuit. Layer 5's
// run_transient instantiates one HistoryState per simulation and
// updates it once per accepted step.
//
// Workflow inside the time-stepping loop:
//
//   1. b_extra = history.compute_b_extra(dt)
//      ^^^ contributes the trap history-term to the right rows
//          of the RHS (cap → node rows, inductor → constraint row).
//   2. cache.solve(mask, b_extra, x)
//   3. history.update_from_state(x, dt)
//      ^^^ reads the just-computed (v_{n+1}, i_{n+1}) and stores
//          them for next step's history.
//
// At simulation start the entries are zero (all-zero IC for V0).
// DC operating-point pre-charge is a follow-up OpenSpec.

#include "pulsim/models/capacitor.hpp"
#include "pulsim/models/inductor.hpp"
#include "pulsim/numeric/dense.hpp"
#include "pulsim/models/transformer.hpp"
#include "pulsim/numeric/types.hpp"
#include "pulsim/pwl/device_pool.hpp"
#include "pulsim/stamping/branch_coord.hpp"
#include "pulsim/topology/graph.hpp"

#include <stdexcept>
#include <string>
#include <vector>

namespace pulsim::pwl {

// -----------------------------------------------------------------------------
// HistoryEntry — one record per dynamic device.
//
// `kind` discriminates whether to use Capacitor:: or Inductor::
// helpers when computing history / updating state.
//
// For an Inductor the entry also caches the absolute state-vector
// index of the branch-current unknown, so update_from_state can
// read i_L directly from `x`.
// -----------------------------------------------------------------------------
struct HistoryEntry {
    Index branch_id;
    Index from;
    Index to;
    DevicePool::StoredKind kind;
    Index inductor_branch_var_id;   // valid only when kind == Inductor
    Real v_prev = Real{0};
    Real i_prev = Real{0};
    // Cached params (avoid pool lookup on the hot path).
    Real C_or_L;   // farads (Capacitor) or henries (Inductor)
};

/// Layer 2 V2 — pre-resolved transformer coupling for the
/// history-cross-term pass. Caches the inductor entries'
/// state-vector row indices and offsets into `entries_` so
/// `compute_b_extra` doesn't need to search at runtime.
struct TransformerCouplingResolved {
    Index p_row;       // p inductor's constraint-row idx
    Index s_row;       // s inductor's constraint-row idx
    Size  p_entry_idx; // index into HistoryState::entries_
    Size  s_entry_idx;
    models::TwoWindingTransformer::Params params;
};

class HistoryState {
public:
    HistoryState(const topology::Graph& graph, const DevicePool& pool)
        : state_size_{pool.state_size(graph)} {
        entries_.reserve(pool.num_dynamic_branches());
        for (Index b_id = 0; b_id < graph.num_branches(); ++b_id) {
            const auto& branch = graph.branch(b_id);
            if (branch.kind != topology::BranchKind::PassiveLinear) {
                continue;
            }
            const auto k = pool.kind_of(branch.id);
            if (k == DevicePool::StoredKind::Capacitor) {
                HistoryEntry e{};
                e.branch_id = branch.id;
                e.from      = branch.from;
                e.to        = branch.to;
                e.kind      = k;
                e.inductor_branch_var_id = -1;
                e.C_or_L    = pool.capacitor_params(branch.id).C;
                entries_.push_back(e);
            } else if (k == DevicePool::StoredKind::Inductor) {
                HistoryEntry e{};
                e.branch_id = branch.id;
                e.from      = branch.from;
                e.to        = branch.to;
                e.kind      = k;
                e.inductor_branch_var_id =
                    pool.branch_var_id_for_inductor(branch.id, graph);
                e.C_or_L    = pool.inductor_params(branch.id).L;
                entries_.push_back(e);
            }
        }

        // Layer 2 V2: resolve transformer couplings into
        // (p_row, s_row, p_entry_idx, s_entry_idx) tuples
        // for fast access during compute_b_extra.
        const auto& couplings = pool.transformer_couplings();
        transformer_couplings_resolved_.reserve(couplings.size());
        for (const auto& tc : couplings) {
            TransformerCouplingResolved tcr{};
            tcr.params = tc.params;
            tcr.p_row = pool.branch_var_id_for_inductor(
                tc.primary_branch_id, graph);
            tcr.s_row = pool.branch_var_id_for_inductor(
                tc.secondary_branch_id, graph);
            // Find entry indices by branch id.
            tcr.p_entry_idx = find_entry_idx_(
                tc.primary_branch_id);
            tcr.s_entry_idx = find_entry_idx_(
                tc.secondary_branch_id);
            transformer_couplings_resolved_.push_back(tcr);
        }
    }

    /// Number of dynamic-device entries tracked.
    [[nodiscard]] Size num_dynamic_branches() const noexcept {
        return entries_.size();
    }

    /// Returns a fresh state-size vector populated with the
    /// trap-companion history contributions on the right rows.
    ///
    /// Capacitor (from, to):
    ///   I_hist = G_eq · v_prev + i_prev   (positive into from-node)
    ///   b_extra(from) += −I_hist
    ///   b_extra(to)   += +I_hist
    ///
    /// Inductor (constraint row at branch_var_id):
    ///   I_hist,L = i_prev + (dt/2L) · v_prev
    ///   b_extra(branch_var_id) += −(2L/dt) · I_hist,L
    ///
    /// `dt` must equal the dt that the cache was built with. Layer
    /// 5's run_transient asserts that before calling.
    [[nodiscard]] Vector compute_b_extra(Real dt) const {
        Vector b_extra;
        compute_b_extra(dt, b_extra);
        return b_extra;
    }

    /// Fill-in-place variant (v2.0 Phase 1, audit finding
    /// `per-step-heap-allocations`): writes into `out`, resizing
    /// only when the size changes — zero heap traffic in the
    /// steady-state transient loop. The returning overload above
    /// delegates here.
    void compute_b_extra(Real dt, Vector& out) const {
        compute_b_extra_(dt, out, /*backward_euler=*/false);
    }

    /// Restart stage (add-discontinuity-restart-rule): backward
    /// Euler over `h_e` is the trapezoidal companion at 2·h_e with the
    /// stored derivative (capacitor i_prev, inductor v_prev) left
    /// out. Same conductance 2C/(2h_e) = C/h_e, so the factor built
    /// at dt = 2·h_e serves; the mutual term (2M/dt)·i_other,n stays.
    void compute_b_extra_backward_euler(Real h_e, Vector& out) const {
        compute_b_extra_(Real{2} * h_e, out, /*backward_euler=*/true);
    }

private:
    void compute_b_extra_(Real dt, Vector& out, bool backward_euler) const {
        out.setZero(static_cast<Index>(state_size_));
        Vector& b_extra = out;
        if (entries_.empty() || dt <= Real{0}) {
            return;
        }
        for (const auto& e : entries_) {
            if (e.kind == DevicePool::StoredKind::Capacitor) {
                models::Capacitor::Params p{e.C_or_L};
                const Real i_hist = models::Capacitor::history_term(
                    e.v_prev, backward_euler ? Real{0} : e.i_prev, dt, p);
                if (stamping::node_is_active(e.from)) {
                    b_extra[e.from] -= i_hist;
                }
                if (stamping::node_is_active(e.to)) {
                    b_extra[e.to]   += i_hist;
                }
            } else {
                // Inductor
                models::Inductor::Params p{e.C_or_L};
                const Real i_hist_L = models::Inductor::history_term(
                    backward_euler ? Real{0} : e.v_prev, e.i_prev, dt, p);
                // Constraint row residual (in J·x + b = 0 form):
                //   v_from − v_to − (2L/dt)·i_L + (2L/dt)·I_hist,L = 0
                // So the assembled `b` part of that row equals
                //   b(row) = +(2L/dt) · I_hist,L
                // and since `cache.solve` does `rhs = -(b_constant
                // + b_extra)`, this contribution lives in b_extra
                // with a POSITIVE sign.
                const Real two_L_over_dt =
                    Real{1} / models::Inductor::g_eq_inv(dt, p);
                b_extra[e.inductor_branch_var_id] +=
                    two_L_over_dt * i_hist_L;
            }
        }

        // Layer 2 V2: transformer cross-coupling history.
        // For each coupling, add `(2M/dt) · i_other_prev` to
        // each winding's constraint row.
        for (const auto& tcr :
             transformer_couplings_resolved_) {
            if (tcr.p_entry_idx >= entries_.size() ||
                tcr.s_entry_idx >= entries_.size()) {
                continue;   // misregistered coupling — skip
            }
            const Real cross =
                models::TwoWindingTransformer::cross_dt(
                    tcr.params, dt);
            const Real i_p_prev =
                entries_[tcr.p_entry_idx].i_prev;
            const Real i_s_prev =
                entries_[tcr.s_entry_idx].i_prev;
            b_extra[tcr.p_row] += cross * i_s_prev;
            b_extra[tcr.s_row] += cross * i_p_prev;
        }
    }

public:

    // ------------------------------------------------------------------
    // TR-BDF2 (v2.0 Phase 3 — the variable-step mode). One composite
    // step over h: a trapezoidal stage to t + γh, then a BDF2 stage
    // to t + h using the stage point and the step start. γ = 2 − √2
    // is what makes the TWO stage matrices identical to the TRAP
    // matrix at dt = γh (the BDF2 derivative coefficient c1 equals
    // 2/γ), so the caller reuses `cache.solve_at(mask, γ·h)` for
    // both stages — one factor per (mask, h).
    //
    // Divided-difference coefficients of the stage-2 derivative
    //   x'(t+h) = (c1·x_1 + c2·x_γ + c3·x_n) / h,
    // with ρ = (1−γ)/γ = 1/√2:
    //   c1 = (1+2ρ)/((1+ρ)(1−γ)) = 2/γ = 2+√2
    //   c2 = −(1+ρ)/(1−γ)        = −(2+3/√2 …) ≈ −4.1213
    //   c3 = ρ²/((1+ρ)(1−γ))     = 1/√2
    // Validated against the dense matrix form to 1e-14 before this
    // was written (scratchpad trbdf2_companion.py).
    // ------------------------------------------------------------------
    static Real trbdf2_gamma() noexcept {
        return Real{2} - std::sqrt(Real{2});
    }
    static Real trbdf2_c1() noexcept {
        return Real{2} + std::sqrt(Real{2});
    }
    static Real trbdf2_c2() noexcept {
        const Real g = trbdf2_gamma();
        const Real rho = (Real{1} - g) / g;
        return -(Real{1} + rho) / (Real{1} - g);
    }
    static Real trbdf2_c3() noexcept {
        return Real{1} / std::sqrt(Real{2});
    }
    /// LTE constant of the composite method (Bank et al.):
    /// err ≈ C·h·(f_n/γ − f_γ/(γ(1−γ)) + f_1/(1−γ)).
    static Real trbdf2_lte_const() noexcept {
        const Real g = trbdf2_gamma();
        return (-Real{3} * g * g + Real{4} * g - Real{2})
               / (Real{12} * (Real{2} - g));
    }

    /// Stage-2 (BDF2) history contribution for the step [t, t+h],
    /// given the stage-1 solution `x_gamma` at t + γh and this
    /// object's stored state at t. The caller solves with the SAME
    /// factor as stage 1 (`solve_at(mask, γ·h)`).
    ///
    /// Capacitor: i_1 = (C/h)(c1·v_1 + c2·v_γ + c3·v_n)
    ///   → companion I_hist2 = −(C/h)(c2·v_γ + c3·v_n), injected
    ///     with the same ± node pattern as the trap history.
    /// Inductor row: v_1 − (L·c1/h)·i_1 + b_row = 0 with
    ///   b_row = −(L/h)(c2·i_γ + c3·i_n); transformer couplings add
    ///   the mutual −(M/h)(c2·i_other,γ + c3·i_other,n).
    void compute_b_extra_trbdf2_stage2(Real h, const Vector& x_gamma,
                                        Vector& out) const {
        out.setZero(static_cast<Index>(state_size_));
        if (entries_.empty() || h <= Real{0}) {
            return;
        }
        const Real c2 = trbdf2_c2();
        const Real c3 = trbdf2_c3();
        for (const auto& e : entries_) {
            if (e.kind == DevicePool::StoredKind::Capacitor) {
                const Real vg =
                    stamping::read_node_voltage(x_gamma, e.from)
                    - stamping::read_node_voltage(x_gamma, e.to);
                const Real i_hist2 =
                    -(e.C_or_L / h) * (c2 * vg + c3 * e.v_prev);
                if (stamping::node_is_active(e.from)) {
                    out[e.from] -= i_hist2;
                }
                if (stamping::node_is_active(e.to)) {
                    out[e.to]   += i_hist2;
                }
            } else {
                const Real ig = x_gamma[e.inductor_branch_var_id];
                out[e.inductor_branch_var_id] +=
                    -(e.C_or_L / h) * (c2 * ig + c3 * e.i_prev);
            }
        }
        for (const auto& tcr : transformer_couplings_resolved_) {
            if (tcr.p_entry_idx >= entries_.size() ||
                tcr.s_entry_idx >= entries_.size()) {
                continue;
            }
            const Real M =
                models::TwoWindingTransformer::mutual_inductance(
                    tcr.params);
            const Real ig_p = x_gamma[tcr.p_row];
            const Real ig_s = x_gamma[tcr.s_row];
            const Real in_p = entries_[tcr.p_entry_idx].i_prev;
            const Real in_s = entries_[tcr.s_entry_idx].i_prev;
            out[tcr.p_row] += -(M / h) * (c2 * ig_s + c3 * in_s);
            out[tcr.s_row] += -(M / h) * (c2 * ig_p + c3 * in_p);
        }
    }

    /// Commit an ACCEPTED TR-BDF2 step: store (v, i) at t+h. The
    /// capacitor current comes from the stage-2 BDF2 derivative —
    /// NOT the trap reconstruction `update_from_state` uses, which
    /// would silently mix discretisations.
    void commit_trbdf2(const Vector& x_final, Real h,
                        const Vector& x_gamma) {
        if (entries_.empty() || h <= Real{0}) {
            return;
        }
        const Real c1 = trbdf2_c1();
        const Real c2 = trbdf2_c2();
        const Real c3 = trbdf2_c3();
        for (auto& e : entries_) {
            const Real v1 =
                stamping::read_node_voltage(x_final, e.from)
                - stamping::read_node_voltage(x_final, e.to);
            if (e.kind == DevicePool::StoredKind::Capacitor) {
                const Real vg =
                    stamping::read_node_voltage(x_gamma, e.from)
                    - stamping::read_node_voltage(x_gamma, e.to);
                e.i_prev = (e.C_or_L / h)
                           * (c1 * v1 + c2 * vg + c3 * e.v_prev);
                e.v_prev = v1;
            } else {
                e.i_prev = x_final[e.inductor_branch_var_id];
                e.v_prev = v1;
            }
        }
    }

    /// Read-only view of the transformer couplings (the TR-BDF2
    /// stepper's LTE needs coupling-aware di/dt).
    [[nodiscard]] const std::vector<TransformerCouplingResolved>&
    transformer_couplings() const noexcept {
        return transformer_couplings_resolved_;
    }

    /// Reads (v_{n+1}, i_{n+1}) per dynamic device from x and
    /// stores them as the new (v_prev, i_prev). Called by Layer 5
    /// AFTER each cache.solve.
    ///
    /// Capacitor:
    ///   v_new = v_from − v_to       (read from x)
    ///   i_new = G_eq · (v_new − v_prev) − i_prev     (companion)
    ///
    /// Inductor:
    ///   v_new = v_from − v_to
    ///   i_new = x[branch_var_id]    (direct unknown)
    void update_from_state(const Vector& x, Real dt) {
        update_from_state_(x, dt, /*backward_euler=*/false);
    }

    /// Commit a restart stage of `h_e`: i_C = (C/h_e)(v − v_n),
    /// the trapezoidal commit at 2·h_e without i_prev; the inductor
    /// commit (read i_L and v_L from x) is the same either way.
    void update_from_state_backward_euler(const Vector& x, Real h_e) {
        update_from_state_(x, Real{2} * h_e, /*backward_euler=*/true);
    }

private:
    void update_from_state_(const Vector& x, Real dt, bool backward_euler) {
        if (entries_.empty() || dt <= Real{0}) {
            return;
        }
        for (auto& e : entries_) {
            const Real v_from = stamping::read_node_voltage(x, e.from);
            const Real v_to   = stamping::read_node_voltage(x, e.to);
            const Real v_new  = v_from - v_to;
            if (e.kind == DevicePool::StoredKind::Capacitor) {
                models::Capacitor::Params p{e.C_or_L};
                const Real g_eq = models::Capacitor::g_eq(dt, p);
                const Real i_new = g_eq * (v_new - e.v_prev)
                                   - (backward_euler ? Real{0} : e.i_prev);
                e.v_prev = v_new;
                e.i_prev = i_new;
            } else {
                // Inductor: read i_L directly from x.
                const Real i_new = x[e.inductor_branch_var_id];
                e.v_prev = v_new;
                e.i_prev = i_new;
            }
        }
    }

public:
    /// SDIRK(2,2) restart (add-discontinuity-restart-rule): between the
    /// two backward-Euler-like stages of one step, move the previous
    /// STATE (capacitor v, inductor i) to the pseudo previous state
    /// x0* = x0 + c·(x1 − x0), c = (1 − γ)/γ, x1 the stage-1 solve.
    /// Stage 2 then is the BE-like solve of size γh from x0*, and the
    /// BE commit after it refreshes the derivative slots as
    /// (x2 − x0*)/(γh) — stage 2's own derivative.
    void extrapolate_previous(const Vector& x1, Real c) {
        for (auto& e : entries_) {
            if (e.kind == DevicePool::StoredKind::Capacitor) {
                const Real v1 = stamping::read_node_voltage(x1, e.from)
                              - stamping::read_node_voltage(x1, e.to);
                e.v_prev += c * (v1 - e.v_prev);
            } else {
                e.i_prev += c * (x1[e.inductor_branch_var_id] - e.i_prev);
            }
        }
    }

    /// TR-BDF2 post-event derivative refresh: replace the DERIVATIVE
    /// slot of each entry (capacitor current, inductor voltage) with
    /// its value in `x_probe`, a trapezoidal probe of step `h_probe`
    /// solved under the post-event mask from this history. The states
    /// (capacitor v_prev, inductor i_prev) are left untouched: the
    /// probe exists to pin them.
    void refresh_derivatives(const Vector& x_probe, Real h_probe) {
        if (entries_.empty() || h_probe <= Real{0}) {
            return;
        }
        for (auto& e : entries_) {
            const Real v_p = stamping::read_node_voltage(x_probe, e.from)
                             - stamping::read_node_voltage(x_probe, e.to);
            if (e.kind == DevicePool::StoredKind::Capacitor) {
                // The probe's own companion current at t + h_probe.
                models::Capacitor::Params p{e.C_or_L};
                e.i_prev = models::Capacitor::g_eq(h_probe, p)
                               * (v_p - e.v_prev)
                           - e.i_prev;
            } else {
                e.v_prev = v_p;
            }
        }
    }

    /// Zero all entries — used at start of simulation (all-zero IC).
    void reset() noexcept {
        for (auto& e : entries_) {
            e.v_prev = Real{0};
            e.i_prev = Real{0};
        }
    }

    /// Seed each entry from a DC operating-point state vector
    /// `dc_x`. Sets:
    ///   Capacitor: v_prev = v_C from dc_x, i_prev = 0
    ///   Inductor:  v_prev = 0,             i_prev = i_L from dc_x
    /// Used by Layer 5 V3's `start_from_dc_op = true` path.
    void seed_from_dc_op(const Vector& dc_x) {
        for (auto& e : entries_) {
            const Real v_from = stamping::read_node_voltage(dc_x, e.from);
            const Real v_to   = stamping::read_node_voltage(dc_x, e.to);
            const Real v_new  = v_from - v_to;
            if (e.kind == DevicePool::StoredKind::Capacitor) {
                e.v_prev = v_new;
                e.i_prev = Real{0};
            } else {
                // Inductor
                e.v_prev = Real{0};
                e.i_prev = dc_x[e.inductor_branch_var_id];
            }
        }
    }

    /// Set a capacitor's companion current: a DC point that holds the
    /// capacitor's node off steady state (a machine's speed / angle
    /// node) is not i_C = 0 (add-mna-native-machines D19).
    void set_capacitor_current(Index branch_id, Real i) {
        for (auto& e : entries_) {
            if (e.branch_id == branch_id &&
                e.kind == DevicePool::StoredKind::Capacitor) {
                e.i_prev = i;
            }
        }
    }

    /// Diagnostic accessor.
    [[nodiscard]] const std::vector<HistoryEntry>& entries() const noexcept {
        return entries_;
    }

    /// Add `d` to entry k's stored current: the loss tracker's right limit
    /// of a heat power that changes at a step start (solver/loss_tracker.hpp,
    /// add-in-kernel-event-losses DECISIONS 17). Capacitor entries only.
    void add_to_i_prev(Size k, Real d) noexcept { entries_[k].i_prev += d; }
    void add_to_v_prev(Size k, Real d) noexcept { entries_[k].v_prev += d; }

    // ----- Layer 5 V3: snapshot/restore for substep correction -----
    //
    // `snapshot()` returns a deep copy of the per-device
    // history entries (`v_prev`, `i_prev`, …). `restore(snap)`
    // overwrites the internal state from such a snapshot.
    //
    // Used by run_transient's substep correction path: before
    // taking a step, snapshot the history; if the step turns
    // out to contain a commutation event, restore and redo as
    // two sub-steps.
    //
    // Round-trip invariant: `restore(snapshot())` is a no-op.
    // ---- v2.0 Phase 4: the COMPLETE companion state, flat ----
    //
    // `initial_state=` restores the MNA vector x and then INVENTS
    // the companion history from it (`seed_from_dc_op`: a
    // capacitor gets i_prev = 0, an inductor v_prev = 0). Those
    // are not the state — each dynamic device carries an
    // independent (v, i) pair — so resuming a run from x alone
    // does not reproduce it. Demonstrated on a minimal RLC: a
    // continuous 2T run and a T-then-resume differ by 2.3e-4
    // where a true resume is ~1e-15.
    //
    // These two carry the real thing: 2 reals per dynamic device,
    // in `entries()` order.
    [[nodiscard]] std::vector<Real> to_flat() const {
        std::vector<Real> out;
        out.reserve(entries_.size() * 2);
        for (const auto& e : entries_) {
            out.push_back(e.v_prev);
            out.push_back(e.i_prev);
        }
        return out;
    }

    void from_flat(const std::vector<Real>& flat) {
        if (flat.size() != entries_.size() * 2) {
            throw std::invalid_argument(
                "HistoryState::from_flat: expected "
                + std::to_string(entries_.size() * 2)
                + " values (2 per dynamic device) but got "
                + std::to_string(flat.size())
                + " — this snapshot belongs to a different "
                  "circuit.");
        }
        for (Size i = 0; i < entries_.size(); ++i) {
            entries_[i].v_prev = flat[2 * i];
            entries_[i].i_prev = flat[2 * i + 1];
        }
    }

    [[nodiscard]] std::vector<HistoryEntry> snapshot() const {
        return entries_;
    }

    /// Fill-in-place snapshot (v2.0 Phase 1): copies into `out`,
    /// reusing its capacity — no heap traffic after the first
    /// step. Pairs with `restore(out)` exactly like `snapshot()`.
    void snapshot_into(std::vector<HistoryEntry>& out) const {
        out.assign(entries_.begin(), entries_.end());
    }

    /// Flat rollback snapshot (update-fixed-step-loop-bookkeeping):
    /// only the two fields a step mutates, as (v_prev, i_prev) pairs.
    void snapshot_into(std::vector<Real>& out) const {
        out.resize(2 * entries_.size());
        for (Size k = 0; k < entries_.size(); ++k) {
            out[2 * k] = entries_[k].v_prev;
            out[2 * k + 1] = entries_[k].i_prev;
        }
    }
    void restore(const std::vector<Real>& snap) {
        for (Size k = 0; k < entries_.size(); ++k) {
            entries_[k].v_prev = snap[2 * k];
            entries_[k].i_prev = snap[2 * k + 1];
        }
    }
    void restore(const std::vector<HistoryEntry>& snap) {
        // We do not enforce snap.size() == entries_.size()
        // because callers always pair snapshot/restore on the
        // same HistoryState instance; mismatch indicates a
        // programmer error that's better caught by the
        // subsequent compute_b_extra mismatched-size aborts.
        entries_ = snap;
    }

private:
    Size find_entry_idx_(Index branch_id) const {
        for (Size i = 0; i < entries_.size(); ++i) {
            if (entries_[i].branch_id == branch_id) {
                return i;
            }
        }
        // Caller misused the API (registered a coupling on
        // a non-inductor branch). Index out of range.
        return entries_.size();
    }

    Size state_size_;
    std::vector<HistoryEntry> entries_;
    std::vector<TransformerCouplingResolved>
        transformer_couplings_resolved_;
};

}  // namespace pulsim::pwl
