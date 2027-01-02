#pragma once

// =============================================================================
// Pulsim — DSED bridge: native C++ CircuitBuilderAdapter (Bridge.11)
// =============================================================================
//
// Pure-C++ port of `python/pulsim/dsed/_builder_bridge.py`. Eliminates
// the GIL roundtrip on `A_matrix() / b_vector(t) / rhs(t, x)` hot-loop
// calls that the Python adapter pays per scheduler step.
//
// Architecture
// ------------
// Holds a non-owning reference to a `PwlStateSpaceCache` and lazily
// resolves the per-mask LTI state-space `(A, b_constant, B)` via the
// existing `cache.compute_lti_state_space(mask)` extractor (Bridge.3
// + 5.1b + 6). Once resolved, subsequent visits to the same mask hit
// an `unordered_map` lookup — no MNA assembly per step.
//
// Time-varying source overlay (Bridge.6) is computed natively via the
// `compute_sine_b_extra / compute_pwm_b_extra / compute_pulse_b_extra`
// helpers — same code path that `run_transient` uses internally, so
// PWL and DSED engines agree on source values bit-for-bit.
//
// Speedup target (buck CCM, 5 ms, 100 kHz, 1007 steps)
// ----------------------------------------------------
//   Python adapter + Python scheduler (Bridge.5)  : 60.8 µs / step
//   Python adapter + native scheduler (Bridge.10) : 22.2 µs / step
//   Native adapter + native scheduler (Bridge.11) : <expected ~2-5 µs / step>
//
// MaskT
// -----
// Templated over the mask type — the canonical instantiation uses
// `topology::SwitchStateMask` which already has a `std::hash`
// specialisation. Other mask types are accepted as long as they're
// hashable and copy-comparable.

#include "pulsim/numeric/dense.hpp"
#include "pulsim/numeric/types.hpp"
#include "pulsim/dsed/event_projection.hpp"
#include "pulsim/blockchain/chain.hpp"
#include "pulsim/dsed/exact_lti.hpp"
#include "pulsim/events/islands.hpp"
#include "pulsim/events/mode_refusal.hpp"
#include "pulsim/events/mode_selector.hpp"
#include "pulsim/pwl/cache.hpp"
#include "pulsim/pwl/device_pool.hpp"
#include "pulsim/pwl/reinit.hpp"
#include "pulsim/solver/step/source_accumulator.hpp"
#include "pulsim/solver/step/stepper.hpp"
#include "pulsim/solver/nominal_view.hpp"
#include "pulsim/solver/unsupported.hpp"
#include "pulsim/sources/pulse_b_extra.hpp"
#include "pulsim/sources/current_waveform_b_extra.hpp"
#include "pulsim/sources/pwm_b_extra.hpp"
#include "pulsim/sources/sine_b_extra.hpp"
#include "pulsim/topology/graph.hpp"
#include "pulsim/topology/switch_state.hpp"

#include <chrono>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <numbers>
#include <optional>
#include <functional>
#include <limits>
#include <map>
#include <stdexcept>
#include <cctype>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

// Phase-0 fix #5: the old ADL hook here mapped SwitchStateMask →
// mode id by TRUNCATING std::hash to int32. Two distinct masks
// colliding in 32 bits silently poisoned StiffnessDetector's
// eigenvalue cache (wrong λ_max → wrong integrator, no diagnostic).
// The adapter now owns an injective, dense `mode_id()` (below) that
// `resolve_mode_id` in scheduler_auto.hpp prefers; the hash shim is
// deleted so any future stateless consumer fails to compile instead
// of aliasing silently.

namespace pulsim::dsed {

/// Native C++ port of `python/pulsim/dsed/_builder_bridge.py`.
/// Satisfies the `HasLTIPerMode` concept the PED schedulers expect.
template <class MaskT = topology::SwitchStateMask>
class NativeCircuitBuilderAdapter {
public:
    /// Per-mask LTI snapshot — mirror of the Python `_mask_cache`
    /// tuple. Owns its matrices (cache_'s extractor returned by value).
    struct LTIEntry {
        DenseMatrix A;                          // n_state × n_state
        Vector       b_constant;                 // n_state — DC sources
        DenseMatrix  b_projection;               // n_state × n_mna
        std::vector<Index> state_row_indices;
        std::vector<bool>  state_is_cap;
        // v2.0 Phase 3 — the algebraic recovery map (see
        // ContinuousLTI): x_full = recover_from_state·x_s
        // + recover_const + recover_from_b·b_extra(t), original
        // MNA coordinates. What lets a diode predicate read v_D
        // out of the reduced state.
        DenseMatrix recover_from_state;         // n_mna × n_state
        Vector recover_const;                   // n_mna
        DenseMatrix recover_from_b;             // n_mna × n_mna
        // ContinuousLTI::recover_*_lo: the map's low parts in a mode whose reduction was
        // refined, else empty (refine_full_into)
        DenseMatrix recover_from_state_lo{}, recover_from_b_lo{};
        Vector recover_const_lo{};
        // v2.0 Phase 3 items 2-3 — the mode's exact stepper (see
        // exact_lti.hpp). For a DC-driven circuit it decomposes A
        // itself. For a SINE-driven one (item 3) it decomposes the
        // AUGMENTED system: each distinct source frequency ω adds an
        // oscillator pair u = (sin ωt, cos ωt) with
        // u̇ = [[0,ω],[−ω,0]]·u, phases and amplitudes folded into
        // the coupling columns — the augmented system is autonomous
        // LTI, so a rectifier under mains drive steps exactly too.
        // `valid == false` (defective basis, e.g. driven exactly at
        // a circuit resonance) falls back to the numeric path.
        ExactLTI exact;
        ExactRoute route;               // 15.2 (D13): the kernel this mode took and why
        Vector exact_b;                 // reduced, augmented-const b
        std::vector<Real> aug_omegas;   // one per oscillator pair
        // the sines' direct share of the recovered vector, R_b·stamp·amp·(cos φ, sin φ):
        // one (sin ωt, cos ωt) column pair per oscillator (n_mna × 2k; the output rule's rows)
        DenseMatrix recover_osc;
        // Z_ω = (iωI − A)⁻¹(q_cos − i·q_sin), one column per ω: the states'
        // forced (sinusoidal steady-state) response. The augmented propagator
        // carries the oscillator states, which reach x as this particular
        // solution (cancelled by the free response at rest), so a propagated
        // signal's error is relative to its forced amplitude |c·R·Z_ω| too, not
        // to the instantaneous state alone (node_pair_voltage_scale).
        Eigen::MatrixXcd forced_z;
        // node_pair_scale_ceiling's row sums per node pair (forced_cols: forced_z's size
        // when `forced` was read; it is filled when the mode's propagator is built)
        struct PairCeil { Index from, to, forced_cols; Real a1, r, b1, forced; };
        mutable std::vector<PairCeil> pair_ceil;
        bool exact_built = false;       // lazy — see item 4 note
        mutable Eigen::MatrixXcd quad_P;   // [R, R_osc]·V (exact_modal_flow), on first use
        std::vector<Real> state_mass;   // C or L per state (energy scale)
        // add-exact-propagator-strategy D14: one reduced column per
        // piecewise-linear source (b_projection of its −1 stamp); the
        // source enters each step as level + ramp (exact_advance_affine).
        DenseMatrix pwl_cols;
        // dependent states (ContinuousLTI::constraint_K): K·x = k
        DenseMatrix constraint_K;
        Vector constraint_k;
        DenseMatrix energy_weight;
        std::vector<std::string> constraint_devices;
        std::vector<std::string> state_labels;
        // add-complementarity-mode-selection D10 (DECISIONS F14): the mode's
        // gauge islands; the recovery map pins each at one node (v = 0),
        // gauge_centre_ moves it to the centre of its OFF diodes' interval
        std::vector<pwl::GaugeIsland> gauges;
        mutable SlowManifoldProjector slow_proj;   // project_slow's dense path (A is fixed per mode)
        bool has_cont_time_ramp = false;
        Vector cont_b_time_slope;
        Vector cont_recover_time_slope;
    };

    /// One impulsive re-initialisation at a mode entry (dependent
    /// states): the fields of the fixed engine's ReinitRecord
    /// (add-branch-form-ideal-switch D4); `sample` is filled by the
    /// bindings from the stored samples.
    struct ReinitRecord {
        Real t = 0;
        std::string kind;                   // "cut_set" | "capacitor_loop"
        std::vector<std::string> devices;   // rows that carry the constraint
        std::vector<std::string> states;    // the dependent states
        Real lambda = 0;                    // V*s (cut-set) or C (loop), signed
        Real dW = 0;                        // energy removed [J], >= 0
        Real projection_gap = 0;            // max |K x+ - k| after the projection
        std::vector<Real> charges;          // per device, C through it (from -> to); NaN: undecided
        std::vector<std::string> area_nodes;   // pwl::impulse_node_areas, V·s per node
        std::vector<Real> areas;
        std::vector<std::string> energy_devices;   // split_collapse_: each switch / diode's share of dW [J]
        std::vector<Real> energies;
    };

    /// @param graph        Circuit's topology graph (non-owning ref).
    /// @param pool         Device pool (non-owning ref).
    /// @param cache        Built PwlStateSpaceCache (non-owning ref).
    /// @param b_extra_fn   Optional user-supplied b_extra(t) callback
    ///                     (full-MNA size). Composes additively with
    ///                     the auto-detected sine/PWM/pulse overlays.
    NativeCircuitBuilderAdapter(
        const topology::Graph& graph,
        const pwl::DevicePool& pool,
        pwl::PwlStateSpaceCache& cache,
        std::function<Vector(Real)> b_extra_fn = nullptr,
        bool loss_port = false)
        : graph_{graph},
          pool_{pool},
          cache_{cache},
          b_extra_fn_{step::size_checked_b_extra(b_extra_fn, pool.state_size(graph))},
          has_dynamic_sources_{detect_dynamic_sources_()},
          has_sine_sources_{detect_sine_()} {
        collect_pwl_sources_();
        cache_.enable_gauge_islands();
        // The LTI extraction drops Newton devices; refuse them here so
        // every caller (not only simulate()) gets the typed refusal.
        require_supported(graph, pool, pwl::Engine::Dsed, loss_port);
    }

    // ----- Continuous-rate control graph (Task 7) -----------------

    /// PEDSimulator::simulate's start: a new run for require_continuous_bound.
    void begin_run() const noexcept { blockchain::begin_run_epoch(); }

    void set_continuous_chain(blockchain::BlockChain* chain) {
        if (!chain) {
            cont_chain_ = nullptr;
            cont_rt_.init(nullptr);
            invalidate_continuous_();
            return;
        }
        chain->compile();
        if (!chain->has_continuous()) {
            cont_chain_ = nullptr;
            cont_rt_.init(nullptr);
            invalidate_continuous_();
            return;
        }
        const auto& csg = chain->continuous_subgraph();
        if (!csg.all_pwa) {
            throw UnsupportedError(
                "dsed", "continuous_block", csg.first_non_pwa_block, csg.first_non_pwa_kind,
                "dsed: continuous block '" + csg.first_non_pwa_block + "' ("
                + csg.first_non_pwa_kind + ") is nonlinear (not piecewise-affine). "
                "Use engine='trbdf2' or 'pwl'.");
        }
        cont_chain_ = chain;
        cont_rt_.init(&csg);
        invalidate_continuous_();
    }

    [[nodiscard]] bool has_continuous() const noexcept {
        return cont_chain_ != nullptr && cont_chain_->has_continuous();
    }
    [[nodiscard]] std::size_t n_continuous_states() const noexcept {
        return has_continuous() ? cont_rt_.sg->n_states() : 0;
    }
    [[nodiscard]] blockchain::ContinuousRuntimeState& continuous_state() noexcept {
        return cont_rt_;
    }
    [[nodiscard]] const blockchain::ContinuousRuntimeState& continuous_state() const noexcept {
        return cont_rt_;
    }
    [[nodiscard]] Size continuous_mode_signature() const noexcept {
        return has_continuous() ? cont_rt_.mode_signature() : Size{0};
    }
    void set_continuous_mode_signature(Size sig) const {
        if (!has_continuous()) return;
        const auto it = cont_modes_by_sig_.find(sig);
        if (it != cont_modes_by_sig_.end() &&
            (cont_rt_.regions != it->second.first || cont_rt_.cmp_states != it->second.second)) {
            cont_rt_.regions = it->second.first;
            cont_rt_.cmp_states = it->second.second;
            invalidate_continuous_();
        }
    }
    [[nodiscard]] std::vector<std::string> continuous_guard_names() const {
        std::vector<std::string> out;
        if (!has_continuous()) return out;
        for (const auto& g : cont_rt_.sg->active_guards(cont_rt_.regions, cont_rt_.cmp_states)) {
            out.push_back(g.name);
        }
        return out;
    }
    [[nodiscard]] Real eval_continuous_guard(int guard_idx, Real t, const Vector& x) const {
        if (!has_continuous() || guard_idx < 0) return Real{1};
        ensure_current_resolved_();
        const LTIEntry& e = *current_entry_;
        cont_xf_.resize(e.recover_from_state.rows());
        recover_sums_(e, t, x, cont_xf_);
        const auto nx = static_cast<Index>(cont_rt_.sg->n_states());
        const Vector xc = (nx > 0 && x.size() >= nx) ? Vector(x.tail(nx)) : Vector{};
        const Real* xc_dot_ptr = nullptr;
        if (nx > 0 && cont_rt_.sg->has_sliding_pi(cont_rt_.regions)) {
            cont_xdot_tmp_.resize(x.size());
            rhs_into(t, x, cont_xdot_tmp_);
            xc_dot_ptr = cont_xdot_tmp_.tail(nx).data();
        }
        const auto g = cont_rt_.sg->eval_guards(
            cont_xf_, xc, cont_chain_->signals(), t, cont_rt_.regions, cont_rt_.cmp_states,
            xc_dot_ptr);
        const auto gi = static_cast<std::size_t>(guard_idx);
        return gi < g.size() ? g[gi] : Real{1};
    }
    void settle_continuous_at(Real t, const Vector& x, bool settle_comparators) {
        if (!has_continuous()) return;
        ensure_current_resolved_();
        const LTIEntry& e = *current_entry_;
        cont_xf_.resize(e.recover_from_state.rows());
        recover_sums_(e, t, x, cont_xf_);
        const auto nx = static_cast<Index>(cont_rt_.sg->n_states());
        const Vector xc = (nx > 0 && x.size() >= nx) ? Vector(x.tail(nx)) : Vector{};
        if (cont_rt_.sg->settle_modes(cont_xf_, xc, cont_chain_->signals(), t,
                                      cont_rt_.regions, cont_rt_.cmp_states,
                                      settle_comparators, Real{1e-12})) {
            invalidate_continuous_();
            ensure_current_resolved_();
        }
        sync_continuous_signals(t, x, /*record=*/false);
    }
    bool fire_continuous_guard(int guard_idx, Real t, const Vector& x) {
        if (!has_continuous() || guard_idx < 0) return false;
        ensure_current_resolved_();
        const LTIEntry& e = *current_entry_;
        cont_xf_.resize(e.recover_from_state.rows());
        recover_sums_(e, t, x, cont_xf_);
        const auto nx = static_cast<Index>(cont_rt_.sg->n_states());
        const auto ny = cont_rt_.sg->n_probes();
        const Vector xc = (nx > 0 && x.size() >= nx) ? Vector(x.tail(nx)) : Vector{};
        const auto gdescs = cont_rt_.sg->active_guards(cont_rt_.regions, cont_rt_.cmp_states);
        if (static_cast<std::size_t>(guard_idx) >= gdescs.size()) return false;
        const auto& gd = gdescs[static_cast<std::size_t>(guard_idx)];
        std::vector<Real> dyp_dt(ny, Real{0});
        if (ny > 0) {
            constexpr Real kEps = Real{1e-8};
            cont_xdot_tmp_.resize(x.size());
            rhs_into(t, x, cont_xdot_tmp_);
            cont_x_eps_.noalias() = x + kEps * cont_xdot_tmp_;
            cont_xf_eps_.resize(e.recover_from_state.rows());
            recover_sums_(e, t + kEps, cont_x_eps_, cont_xf_eps_);
            for (Size j = 0; j < ny; ++j) {
                const Index idx = cont_rt_.sg->probes[j].mna_idx;
                if (idx >= 0 && idx < cont_xf_.size()) {
                    dyp_dt[j] = (cont_xf_eps_[idx] - cont_xf_[idx]) / kEps;
                }
            }
        }
        const bool ch = cont_rt_.sg->apply_guard_transition(
            gd, cont_xf_, xc,
            cont_chain_->signals(), t, cont_rt_.regions, cont_rt_.cmp_states,
            dyp_dt.empty() ? nullptr : dyp_dt.data(), &cont_rt_.xdot_n);
        const int skip_pwa = (gd.kind == blockchain::ContinuousSubgraph::GuardDescriptor::Kind::Pwa)
            ? gd.owner_idx : -1;
        cont_rt_.sg->settle_modes(cont_xf_, xc, cont_chain_->signals(), t,
                                  cont_rt_.regions, cont_rt_.cmp_states,
                                  /*settle_comparators=*/false, Real{1e-12}, skip_pwa);
        invalidate_continuous_();
        sync_continuous_signals(t, x, /*record=*/true);
        return ch;
    }
    void sync_continuous_signals(Real t, const Vector& x, bool record) const {
        if (!has_continuous()) return;
        ensure_current_resolved_();
        const LTIEntry& e = *current_entry_;
        cont_xf_.resize(e.recover_from_state.rows());
        recover_sums_(e, t, x, cont_xf_);
        const auto& csg = *cont_rt_.sg;
        const auto nx = static_cast<Size>(csg.n_states());
        const auto ny = static_cast<Size>(csg.n_probes());
        std::vector<Real> yp(ny, Real{0});
        for (Size j = 0; j < ny; ++j) {
            const Index idx = csg.probes[j].mna_idx;
            if (idx >= 0 && idx < cont_xf_.size()) yp[j] = cont_xf_[idx];
        }
        std::vector<Real> xc_v(nx, Real{0});
        const Index x_off = x.size() - static_cast<Index>(nx);
        for (Size i = 0; i < nx; ++i) {
            xc_v[i] = x[x_off + static_cast<Index>(i)];
            cont_rt_.xc_n[static_cast<Index>(i)] = xc_v[i];
        }
        std::vector<Real> fc_v, u_v;
        csg.eval<Real>(xc_v.data(), yp.data(), cont_chain_->signals(), t, false,
                       cont_rt_.regions, cont_rt_.cmp_states, fc_v, u_v, cont_rt_.cont_vals, nullptr);
        for (Size i = 0; i < nx; ++i) {
            if (!csg.is_sliding_state(i, cont_rt_.regions)) {
                cont_rt_.xdot_n[static_cast<Index>(i)] = fc_v[i];
            }
        }
        cont_chain_->sync_continuous_signals(t, cont_rt_.cont_vals, record);
    }
    void invalidate_continuous_constants() {
        if (!has_continuous()) return;
        cont_mask_cache_.clear();
        invalidate_continuous_();
    }

    // ----- HasLTIPerMode contract --------------------------------

    [[nodiscard]] const DenseMatrix& A_matrix() const {
        ensure_current_resolved_();
        return current_entry_->A;
    }

    /// Rows of K·x = k on the active mask (0 on every structural mode).
    [[nodiscard]] Index n_constraints() const {
        ensure_current_resolved_();
        return current_entry_->constraint_K.rows();
    }

    [[nodiscard]] Vector b_vector(Real t) const {
        ensure_current_resolved_();
        Vector out = current_entry_->b_constant;
        if (has_dynamic_sources_) {
            const Vector& b_extra = build_time_varying_b_extra_(t);
            out.noalias() += current_entry_->b_projection * b_extra;
        }
        if (current_entry_->has_cont_time_ramp) {
            out.noalias() += current_entry_->cont_b_time_slope * t;
        }
        return out;
    }

    [[nodiscard]] Vector rhs(Real t, const Vector& x) const {
        ensure_current_resolved_();
        Vector r = current_entry_->A * x;
        if (!has_dynamic_sources_) {
            r += current_entry_->b_constant;
        } else {
            // Inline the b_vector logic to avoid building b_extra
            // twice if rhs() is called inside a tight RK45 stage.
            const Vector& b_extra = build_time_varying_b_extra_(t);
            r += current_entry_->b_constant
                + current_entry_->b_projection * b_extra;
        }
        if (current_entry_->has_cont_time_ramp) {
            r.noalias() += current_entry_->cont_b_time_slope * t;
        }
        return r;
    }

    /// rhs(t, x) into `out` with no heap call once `out` is sized (the exact
    /// locator's uncertified dip check; a b_extra_fn still returns a vector), the
    /// same sums in the same order as rhs()
    void rhs_into(Real t, const Vector& x, Vector& out) const {
        ensure_current_resolved_();
        out.noalias() = current_entry_->A * x;
        if (!has_dynamic_sources_) {
            out += current_entry_->b_constant;
        } else {
            // rhs()'s `r += b_constant + b_projection * b_extra` as Eigen evaluates it
            // (EIGEN_CATCH_ASSIGN_XPR_OP_PRODUCT: the sum first, then the product added
            // in place), spelled out so the product needs no temporary
            out += current_entry_->b_constant;
            out.noalias() += current_entry_->b_projection * build_time_varying_b_extra_(t);
        }
        if (current_entry_->has_cont_time_ramp) {
            out.noalias() += current_entry_->cont_b_time_slope * t;
        }
    }

    [[nodiscard]] const MaskT& current_mask() const {
        if (!current_mask_set_) {
            throw std::runtime_error(
                "NativeCircuitBuilderAdapter: current_mask not set. "
                "The scheduler should call set_mask() before any "
                "rhs / A_matrix / b_vector query.");
        }
        return current_mask_;
    }

    void set_mask(const MaskT& m) {
        current_mask_ = m;
        current_mask_set_ = true;
        current_entry_ = nullptr;   // invalidate hot pointer
        plain_entry_ = nullptr;
    }

    // ----- Diagnostics -------------------------------------------

    /// State-vector size for the currently-active mask. Triggers a
    /// mask resolution if not already cached.
    [[nodiscard]] int n_state() const {
        ensure_current_resolved_();
        return static_cast<int>(current_entry_->A.rows());
    }

    /// All-zero initial state (the dispatcher's default when the
    /// user doesn't supply `initial_state`).
    [[nodiscard]] Vector initial_state_zero() const {
        return Vector::Zero(n_state());
    }

    /// Whether the time-varying overlay path is enabled. Useful for
    /// tests + diagnostics; the hot loop reads this once at
    /// construction and branches inside b_vector / rhs.
    [[nodiscard]] bool has_dynamic_sources() const noexcept {
        return has_dynamic_sources_;
    }

    /// Number of distinct masks resolved so far. Useful for tests:
    /// after a full PED run, this should equal the number of
    /// gate-modes the converter visited.
    [[nodiscard]] std::size_t num_cached_masks() const noexcept {
        return has_continuous() ? cont_mask_cache_.size() : mask_cache_.size();
    }

    /// v2.0 Phase 3 — v(from) − v(to) reconstructed from the reduced
    /// state under the CURRENT mask, via the algebraic recovery map.
    ///
    /// This is what a diode event predicate evaluates: the branch
    /// voltage of a device the reduction eliminated. Either node may
    /// be ground (kGround = −1), contributing exactly 0.
    ///
    /// Cost: two dense dot products of length n_state, plus — only
    /// when the circuit has time-varying sources — one b_extra build
    /// and two more of length n_mna. Illinois calls this ~30 times
    /// per located event; events are sparse, so correctness beats
    /// caching here.
    /// `left_by` > 0 reads a source jumping at t at its left limit
    /// (build_time_varying_b_extra_).
    [[nodiscard]] Real node_pair_voltage(Index from, Index to,
                                           Real t,
                                           const Vector& x,
                                           Real left_by = Real{0}) const {
        // plain_entry_: the resolved entry of a mode without a gauge island, so the
        // gauge test costs nothing beyond the resolution test it replaces
        const LTIEntry* ep = plain_entry_;
        if (ep == nullptr) [[unlikely]] {
            ensure_current_resolved_();
            // a node's potential may depend on the island's centre
            if (!current_entry_->gauges.empty()) return gauge_pair_voltage_(from, to, t, x, left_by);
            ep = current_entry_;
        }
        const LTIEntry& e = *ep;
        const Vector* b_extra =
            has_dynamic_sources_ ? &build_time_varying_b_extra_(t, left_by) : nullptr;
        auto node_v = [&](Index n) -> Real {
            if (n < 0) {
                return Real{0};
            }
            Real v = e.recover_from_state.row(n).dot(x)
                     + e.recover_const[n];
            if (b_extra) {
                v += e.recover_from_b.row(n).dot(*b_extra);
            }
            if (e.has_cont_time_ramp) {
                v += e.cont_recover_time_slope[n] * t;
            }
            return v;
        };
        return node_v(from) - node_v(to);
    }

    /// The rounding scale of node_pair_voltage: the same sums with every
    /// term taken in absolute value, |c|ᵀ(|R||x| + |r| + |R_b||b|). Times the
    /// unit round-off (and the summation length) it bounds the error of the
    /// recovered voltage (the inner-product bound).
    [[nodiscard]] Real node_pair_voltage_scale(Index from, Index to, Real t,
                                               const Vector& x) const {
        ensure_current_resolved_();
        const LTIEntry& e = *current_entry_;
        const Vector* b_extra =
            has_dynamic_sources_ ? &build_time_varying_b_extra_(t, Real{0}) : nullptr;
        auto node_s = [&](Index n) -> Real {
            if (n < 0) return Real{0};
            Real v = e.recover_from_state.row(n).cwiseAbs().dot(x.cwiseAbs())
                     + std::abs(e.recover_const[n]);
            if (b_extra) v += e.recover_from_b.row(n).cwiseAbs().dot(b_extra->cwiseAbs());
            if (e.has_cont_time_ramp) v += std::abs(e.cont_recover_time_slope[n] * t);
            return v;
        };
        return node_s(from) + node_s(to);
    }

    /// |b_extra(t)|∞ from the memo (0 without time-varying sources; +inf with a user
    /// b_extra_fn, which is never memoised: no cheap ceiling).
    [[nodiscard]] Real source_abs_max(Real t) const {
        if (!has_dynamic_sources_) return Real{0};
        if (b_extra_fn_) return std::numeric_limits<Real>::infinity();
        (void)build_time_varying_b_extra_(t, Real{0});
        return bx_absmax_[bx_last_];
    }

    /// Ceilings of node_pair_voltage_scale and node_pair_voltage_forced in the current
    /// mode, for any state with |x|∞ <= xinf at a time with |b_extra|∞ <= binf:
    ///   S <= (Σ_j |R_from,j| + |R_to,j|)·xinf + |r_from| + |r_to| + (Σ_k |Rb_from,k| + |Rb_to,k|)·binf
    /// (Hölder), the row sums cached per node pair and mode. {+inf, +inf} where the scale
    /// has a term these do not bound (a continuous graph's time ramp, a gauge island).
    /// The scheduler's pre-test of a diode predicate's significance bound: a value far
    /// above the ceiling is significant without the bound's own reads.
    [[nodiscard]] std::pair<Real, Real> node_pair_scale_ceiling(Index from, Index to, Real xinf,
                                                                Real binf) const {
        ensure_current_resolved_();
        const LTIEntry& e = *current_entry_;
        constexpr Real inf = std::numeric_limits<Real>::infinity();
        // (a continuous graph re-augments its entries as its regions change: no cached sums)
        if (has_continuous() || e.has_cont_time_ramp || !e.gauges.empty()) return {inf, inf};
        const Index kf = e.forced_z.cols();
        for (const auto& c : e.pair_ceil)
            if (c.from == from && c.to == to && c.forced_cols == kf)
                return {c.a1 * xinf + c.r + (has_dynamic_sources_ ? c.b1 * binf : Real{0}), c.forced};
        typename LTIEntry::PairCeil c{from, to, kf, Real{0}, Real{0}, Real{0},
                                      node_pair_voltage_forced(from, to)};
        for (const Index n : {from, to}) {
            if (n < 0) continue;
            c.a1 += e.recover_from_state.row(n).cwiseAbs().sum();
            c.r += std::abs(e.recover_const[n]);
            c.b1 += e.recover_from_b.row(n).cwiseAbs().sum();
        }
        e.pair_ceil.push_back(c);
        return {c.a1 * xinf + c.r + (has_dynamic_sources_ ? c.b1 * binf : Real{0}), c.forced};
    }

    /// Σ_ω |c·R·Z_ω|: the forced (sinusoidal steady-state) amplitude of a node
    /// pair's voltage in the current mode (LTIEntry::forced_z); 0 without
    /// sine sources or before the mode's propagator is built.
    [[nodiscard]] Real node_pair_voltage_forced(Index from, Index to) const {
        ensure_current_resolved_();
        const LTIEntry& e = *current_entry_;
        Real forced = Real{0};
        for (Index j = 0; j < e.forced_z.cols(); ++j) {
            std::complex<Real> c{0};
            if (from >= 0) c += e.recover_from_state.row(from).template cast<std::complex<Real>>().dot(e.forced_z.col(j));
            if (to >= 0) c -= e.recover_from_state.row(to).template cast<std::complex<Real>>().dot(e.forced_z.col(j));
            forced += std::abs(c);
        }
        return forced;
    }

    /// The summation length of node_pair_voltage (state plus source terms).
    [[nodiscard]] Index node_pair_voltage_terms() const {
        ensure_current_resolved_();
        const LTIEntry& e = *current_entry_;
        return e.recover_from_state.cols() + (has_dynamic_sources_ ? e.recover_from_b.cols() : 0) + 1;
    }

    /// v2.0 Phase 3 item 2 — the current mode's exact stepper, or
    /// nullptr when it does not apply (time-varying sources, or a
    /// defective eigenbasis for this mask). The scheduler treats
    /// nullptr as "integrate numerically", so falling back is
    /// always safe.
    /// Whether the CURRENT mask can be stepped exactly. Builds the
    /// stepper on first ask (cheap flag check afterwards).
    [[nodiscard]] bool has_exact_step() const {
        ensure_current_resolved_();
        ensure_exact_built_(*current_entry_);
        return current_entry_->exact.valid;
    }

    /// Whether the current mask has a tier-1 (eigenbasis) exact step.
    [[nodiscard]] bool has_tier1_step() const {
        return has_exact_step() && current_entry_->exact.basis;
    }
    /// Whether any switch or diode is in branch form.
    [[nodiscard]] bool any_branch_form() const {
        for (Index b = 0; b < graph_.num_branches(); ++b)
            if (pool_.is_registered(b) && pool_.is_branch_form(b)) return true;
        return false;
    }

    /// add-exact-propagator-strategy 13.2: with `engine='exact'` a
    /// segment the exact kernel cannot step (tier 3) is refused unless
    /// the caller allows implicit segments.
    void set_refuse_implicit(bool on) noexcept { refuse_implicit_ = on; }

    /// Called by the schedulers where the current mode has no exact step
    /// and they would integrate it numerically: refuses when asked to,
    /// naming the D11 rule ('source' for a user b_extra_fn, else 'cost').
    void refuse_implicit_step(Real t) const {
        if (!refuse_implicit_) return;
        ensure_current_resolved_();
        const bool src = static_cast<bool>(b_extra_fn_);
        const std::string& why = current_entry_->exact.reason;
        char tb[32];
        std::snprintf(tb, sizeof tb, "%.9e", t);
        throw UnsupportedError(
            "dsed", src ? "source" : "cost", "", "",
            std::string{"engine='exact' at t = "} + tb + " s: this segment's mode has no "
            "exact step (" + (why.empty() ? std::string{"no closed form"} : why) + "). "
            "Pass allow_implicit_segments=True to integrate it numerically, or use "
            "engine='pwl' / 'trbdf2'.");
    }

    /// The step's source level and ramp (pwl_c0_, pwl_c1_) from t: true when
    /// the step is affine (a PWL source or a continuous-time ramp).
    bool fill_affine_(const LTIEntry& e, Real t, Index n, Index k) const {
        const bool pwl = !pwl_sources_.empty();
        if (!pwl && !e.has_cont_time_ramp) return false;
        pwl_c0_.setZero(n + 2 * k);
        pwl_c1_.setZero(n + 2 * k);
        if (pwl) {
            // level and ramp of every PWL source just after t; the
            // scheduler never steps across a corner (next_source_corner_after)
            const auto m = static_cast<Index>(pwl_sources_.size());
            pwl_v_.resize(m);
            pwl_s_.resize(m);
            for (Index j = 0; j < m; ++j) {
                const auto [v, sl] = pwl_value_slope_(pwl_sources_[static_cast<Size>(j)], t);
                pwl_v_[j] = v;
                pwl_s_[j] = sl;
            }
            pwl_c0_.head(n).noalias() = e.pwl_cols * pwl_v_;
            pwl_c1_.head(n).noalias() = e.pwl_cols * pwl_s_;
        }
        if (e.has_cont_time_ramp) {
            pwl_c0_.head(n).noalias() += e.cont_b_time_slope * t;
            pwl_c1_.head(n).noalias() += e.cont_b_time_slope;
        }
        return true;
    }

    /// Advance the reduced state from absolute time `t` by `h`,
    /// exactly. For a sine-driven circuit the oscillator sub-state
    /// is rebuilt from `t` analytically on every call, so phase
    /// never drifts however many steps are taken.
    [[nodiscard]] Vector exact_advance_state(Real t, const Vector& x,
                                               Real h) const {
        Vector out(x.size());
        exact_advance_state_into(t, x, h, out);
        return out;
    }

    /// Same, into `out` (sized like x, distinct from x): no heap
    /// allocation once the mode's workspaces exist.
    void exact_advance_state_into(Real t, const Vector& x, Real h,
                                  Vector& out) const {
        ensure_current_resolved_();
        ensure_exact_built_(*current_entry_);
        const LTIEntry& e = *current_entry_;
        const auto n = x.size();
        const auto k =
            static_cast<Index>(e.aug_omegas.size());
        const bool affine_step = fill_affine_(e, t, n, k);
        if (k == 0) {
            if (affine_step) {
                exact_advance_affine_into(e.exact, x, h, pwl_c0_, pwl_c1_, out);
            } else {
                exact_advance_into(e.exact, x, h, out);
            }
            return;
        }
        aug_in_.resize(n + 2 * k);
        aug_out_.resize(n + 2 * k);
        aug_in_.head(n) = x;
        for (Index j = 0; j < k; ++j) {
            const Real w = e.aug_omegas[static_cast<Size>(j)];
            aug_in_[n + 2 * j]     = std::sin(w * t);
            aug_in_[n + 2 * j + 1] = std::cos(w * t);
        }
        if (affine_step) {
            exact_advance_affine_into(e.exact, aug_in_, h, pwl_c0_, pwl_c1_, aug_out_);
        } else {
            exact_advance_into(e.exact, aug_in_, h, aug_out_);
        }
        out = aug_out_.head(n);
    }

    /// The time mean of the reduced state over [t, t + h] from (t, x) under the
    /// current mask, in closed form (exact_mean_into), with the same sources as
    /// exact_advance_state_into. False where there is none (tier 4, no exact step).
    bool exact_mean_state_into(Real t, const Vector& x, Real h, Vector& out) const {
        ensure_current_resolved_();
        ensure_exact_built_(*current_entry_);
        const LTIEntry& e = *current_entry_;
        const auto n = x.size();
        const auto k = static_cast<Index>(e.aug_omegas.size());
        const bool affine_step = fill_affine_(e, t, n, k);
        Vector out_aug(n + 2 * k);
        Vector in = x;
        if (k > 0) {
            in.conservativeResize(n + 2 * k);
            for (Index j = 0; j < k; ++j) {
                const Real w = e.aug_omegas[static_cast<Size>(j)];
                in[n + 2 * j]     = std::sin(w * t);
                in[n + 2 * j + 1] = std::cos(w * t);
            }
        }
        if (!exact_mean_into(e.exact, in, h, affine_step ? &pwl_c0_ : nullptr,
                             affine_step ? &pwl_c1_ : nullptr, out_aug))
            return false;
        out = out_aug.head(n);
        return true;
    }

    /// add-exact-propagator-strategy 10.1 (D8): one full grid step of
    /// length h as x ← Φ·x + Γ from the (mask, h) cache (the mask is the
    /// entry, h the key, bitwise). False, nothing written, where the pair
    /// does not apply: no exact step, a piecewise-linear source (its level
    /// changes per piece: shortcut, the caller takes the modal step; upgrade
    /// when a pulse-driven fixed run needs the n² step), or the byte budget
    /// spent on other pairs.
    bool exact_fixed_step_into(Real t, const Vector& x, Real h, Vector& out) const {
        ensure_current_resolved_();
        ensure_exact_built_(*current_entry_);
        const LTIEntry& e = *current_entry_;
        if (!e.exact.valid || e.exact.tier == 4 || !pwl_sources_.empty() || e.has_cont_time_ramp) return false;
        const PhiGamma* pg = nullptr;
        auto& c = e.exact.pg_cache;
        for (std::size_t i = 0; i < c.size(); ++i)
            if (c[i].h == h) { pg = &c[i]; break; }
        if (pg == nullptr) {
            const auto N = static_cast<std::size_t>(
                x.size() + 2 * static_cast<Index>(e.aug_omegas.size()));
            const std::size_t bytes = (N * N + N) * sizeof(Real);
            constexpr std::size_t kPerMask = 4;   // h = dt plus a few edge-cut lengths at most
            // the oldest pair of this mask goes when it holds kPerMask; refuse before evicting
            const std::size_t freed = c.size() >= kPerMask
                ? (static_cast<std::size_t>(c.front().Phi.size()) + c.front().Gamma.size()) * sizeof(Real) : 0;
            if (pg_bytes_ - freed + bytes > pg_budget_) { ++n_pg_refused_; return false; }
            if (freed > 0) {
                pg_bytes_ -= freed;
                c.erase(c.begin());
            }
            c.push_back(make_phi_gamma(e.exact, h));
            pg_bytes_ += bytes;
            ++n_pg_builds_;
            pg = &c.back();
        }
        const auto n = x.size();
        const auto k = static_cast<Index>(e.aug_omegas.size());
        if (k == 0) {
            phi_gamma_step_into(*pg, x, out);
        } else {
            aug_in_.resize(n + 2 * k);
            aug_out_.resize(n + 2 * k);
            aug_in_.head(n) = x;
            for (Index j = 0; j < k; ++j) {
                const Real w = e.aug_omegas[static_cast<Size>(j)];
                aug_in_[n + 2 * j]     = std::sin(w * t);
                aug_in_[n + 2 * j + 1] = std::cos(w * t);
            }
            phi_gamma_step_into(*pg, aug_in_, aug_out_);
            out = aug_out_.head(n);
        }
        const auto N = static_cast<std::size_t>(pg->Gamma.size());
        ++n_fixed_steps_;
        fixed_flops_ += N * N + N;
        return true;
    }
    /// 10.4 counters: fixed (Φ, Γ) steps, pairs built, multiply-adds of
    /// those steps, cells the budget sent to the modal step (a count of
    /// steps, not of pairs); the budget in bytes.
    [[nodiscard]] std::size_t n_fixed_steps() const noexcept { return n_fixed_steps_; }
    [[nodiscard]] std::size_t n_phi_gamma_builds() const noexcept { return n_pg_builds_; }
    [[nodiscard]] std::size_t fixed_step_flops() const noexcept { return fixed_flops_; }
    [[nodiscard]] std::size_t n_phi_gamma_refused() const noexcept { return n_pg_refused_; }
    [[nodiscard]] std::size_t phi_gamma_bytes() const noexcept { return pg_bytes_; }
    void set_phi_gamma_budget(std::size_t bytes) noexcept { pg_budget_ = bytes; }

    /// The first corner of a piecewise-linear source strictly after t
    /// (+∞ when there is none): a time event of the scheduler, so no
    /// exact step straddles a change of a source's piece (D14).
    [[nodiscard]] Real next_source_corner_after(Real t) const {
        Real c = std::numeric_limits<Real>::infinity();
        for (const auto& ps : pwl_sources_) {
            switch (ps.kind) {
            case PwlSource::PulseV:
                c = std::min(c, models::PulseVoltageSource::next_corner_after(
                                    pool_.pulse_voltage_source_params(ps.branch), t));
                break;
            case PwlSource::PulseI:
                c = std::min(c, models::PulseVoltageSource::next_corner_after(
                                    pool_.pulse_current_source_params(ps.branch).w, t));
                break;
            case PwlSource::TableI:
                c = std::min(c, pool_.pwl_current_source_params(ps.branch)
                                    .w.next_breakpoint_after(t));
                break;
            case PwlSource::PwmV:
            default:
                c = std::min(c, models::PWMVoltageSource::next_corner_after(
                                    pool_.pwm_voltage_source_params(ps.branch), t));
            }
        }
        return c;
    }

    // ----- the inputs as an exosystem (recorders' closed forms) ---------
    // fixes/exact-buck-integrals.md, "Time-varying sources". Within a step
    // every source this adapter propagates exactly is the state of an
    // autonomous u' = S·u: per distinct sine frequency ω (the engine's
    // oscillator pair) u = (sin ωt, cos ωt); per piecewise-linear source its
    // level v (PWM, pulse, table) and, under `ramp`, its slope σ (v' = σ,
    // σ' = 0: degree 1, the level + ramp the engine steps with). Then
    // ẋ = A·x + Bx·u + b_dc and x_full = Rx·x + Ru·u + rc: no quadrature.

    /// A user b_extra_fn: a source with no closed form.
    [[nodiscard]] bool has_user_source_fn() const noexcept {
        return static_cast<bool>(b_extra_fn_);
    }
    /// The exosystem's size under `ramp`.
    [[nodiscard]] Index exo_size(bool ramp) const {
        Index ramps = 0;
        for (const auto& ps : pwl_sources_) ramps += ramp && ps.kind != PwlSource::PwmV ? 1 : 0;
        return 2 * static_cast<Index>(sine_inputs_().omegas.size())
               + static_cast<Index>(pwl_sources_.size()) + ramps;
    }
    /// u at t (a step from t: the levels and slopes just after t, as
    /// exact_advance_state_into reads them); `ramp` is set when some slope
    /// is not 0 and then u holds the slopes too.
    void exo_state(Real t, Vector& u, bool& ramp) const {
        const auto& si = sine_inputs_();
        const auto k = static_cast<Index>(si.omegas.size());
        const auto m = static_cast<Index>(pwl_sources_.size());
        ramp = false;
        Vector v(m), s(m);
        for (Index j = 0; j < m; ++j) {
            const auto [vj, sj] = pwl_value_slope_(pwl_sources_[static_cast<Size>(j)], t);
            v[j] = vj;
            s[j] = sj;
            ramp = ramp || sj != Real{0};
        }
        u.resize(exo_size(ramp));
        for (Index j = 0; j < k; ++j) {
            const Real w = si.omegas[static_cast<Size>(j)];
            u[2 * j] = std::sin(w * t);
            u[2 * j + 1] = std::cos(w * t);
        }
        u.segment(2 * k, m) = v;
        Index r = 2 * k + m;
        for (Index j = 0; j < m && ramp; ++j) {
            if (pwl_sources_[static_cast<Size>(j)].kind != PwlSource::PwmV) u[r++] = s[j];
        }
    }
    /// u at the end t1 = t0 + L of a step that started from u0 (exo_state at
    /// t0): the oscillators at t1, the levels v + σ·L (a corner's left
    /// limit), the slopes kept.
    void exo_advance(Real t1, Real L, bool ramp, const Vector& u0, Vector& u1) const {
        const auto& si = sine_inputs_();
        const auto k = static_cast<Index>(si.omegas.size());
        const auto m = static_cast<Index>(pwl_sources_.size());
        u1 = u0;
        for (Index j = 0; j < k; ++j) {
            const Real w = si.omegas[static_cast<Size>(j)];
            u1[2 * j] = std::sin(w * t1);
            u1[2 * j + 1] = std::cos(w * t1);
        }
        Index r = 2 * k + m;
        for (Index j = 0; j < m && ramp; ++j) {
            if (pwl_sources_[static_cast<Size>(j)].kind != PwlSource::PwmV) {
                u1[2 * k + j] += u0[r++] * L;
            }
        }
    }
    /// The current mask's coupling: S (q×q), Bx (n×q), b_dc (n), Ru
    /// (n_mna×q), rc (n_mna).
    struct ExoInputs {
        DenseMatrix S, Bx, Ru;
        Vector b_dc, rc;
    };
    [[nodiscard]] ExoInputs exo_inputs(bool ramp) const {
        ensure_current_resolved_();
        const LTIEntry& e = *current_entry_;
        const auto& si = sine_inputs_();
        const auto k = static_cast<Index>(si.omegas.size());
        const auto m = static_cast<Index>(pwl_sources_.size());
        const Index q = exo_size(ramp);
        DenseMatrix G = DenseMatrix::Zero(e.b_projection.cols(), q);   // u -> b_extra
        DenseMatrix S = DenseMatrix::Zero(q, q);
        for (Index j = 0; j < k; ++j) {
            G.col(2 * j) = si.g_sin.col(j);
            G.col(2 * j + 1) = si.g_cos.col(j);
            S(2 * j, 2 * j + 1) = si.omegas[static_cast<Size>(j)];
            S(2 * j + 1, 2 * j) = -si.omegas[static_cast<Size>(j)];
        }
        Index r = 2 * k + m;
        for (Index j = 0; j < m; ++j) {
            G.col(2 * k + j) = pwl_stamp_(pwl_sources_[static_cast<Size>(j)]);
            if (ramp && pwl_sources_[static_cast<Size>(j)].kind != PwlSource::PwmV) {
                S(2 * k + j, r++) = Real{1};
            }
        }
        ExoInputs out;
        out.S = std::move(S);
        out.Bx = e.b_projection * G;
        out.Ru = e.recover_from_b * G;
        out.b_dc = e.b_constant + e.b_projection * si.dc;
        out.rc = e.recover_const + e.recover_from_b * si.dc;
        return out;
    }
    /// A waveform current source's value over (u, 1) (size q + 1); empty
    /// when `branch` is none of them.
    [[nodiscard]] Vector exo_current_row(Index branch, bool ramp) const {
        using K = pwl::DevicePool::StoredKind;
        const auto& si = sine_inputs_();
        const auto k = static_cast<Index>(si.omegas.size());
        Vector row = Vector::Zero(exo_size(ramp) + 1);
        if (!pool_.is_registered(branch)) return {};
        if (pool_.kind_of(branch) == K::SineCurrentSource) {
            const auto& p = pool_.sine_current_source_params(branch).w;
            row[row.size() - 1] = p.v_dc;
            if (p.frequency > Real{0}) {
                const Real w = Real{2} * std::numbers::pi_v<Real> * p.frequency;
                for (Index j = 0; j < k; ++j) {
                    if (si.omegas[static_cast<Size>(j)] != w) continue;
                    row[2 * j] = p.v_amplitude * std::cos(p.phase);
                    row[2 * j + 1] = p.v_amplitude * std::sin(p.phase);
                }
            }
            return row;
        }
        for (Size j = 0; j < pwl_sources_.size(); ++j) {
            if (pwl_sources_[j].branch == branch && pwl_sources_[j].src_var == kInvalidIndex) {
                row[2 * k + static_cast<Index>(j)] = Real{1};
                return row;
            }
        }
        return {};
    }

    /// Event-scan step of the current mode (exact_scan_step).
    [[nodiscard]] Real exact_scan_step() const {
        ensure_current_resolved_();
        ensure_exact_built_(*current_entry_);
        return pulsim::dsed::exact_scan_step(current_entry_->exact);
    }

    /// The event scan's no-crossing certificate data (F-X-5): the current mode's
    /// tier-1 propagator and z̈(0) = Λ(Λz + w + V⁻¹c0) + V⁻¹c1 at (t, x), z = V⁻¹x
    /// (exact_chord_step's modal second derivative; c0 / c1 the piecewise-linear
    /// sources' level and slope at t). nullptr when the mode has no tier-1 basis.
    /// With sine sources the modes are the AUGMENTED system's (N = n + 2k, the
    /// oscillator pairs u = (sin ωt, cos ωt) included): z = V⁻¹(x, u(t)); the
    /// predicate's direct share of u is node_pair_osc's row (its source term).
    [[nodiscard]] const ExactLTI* exact_scan_modes(Real t, const Vector& x, Eigen::VectorXcd& z,
                                                   Eigen::VectorXcd& zdd) const {
        ensure_current_resolved_();
        ensure_exact_built_(*current_entry_);
        const LTIEntry& le = *current_entry_;
        const ExactLTI& e = le.exact;
        const auto n = x.size();
        const auto ka = static_cast<Index>(le.aug_omegas.size());
        const Index N = n + 2 * ka;
        if (!e.valid || !e.scan_basis || e.V_re.rows() != N) return nullptr;
        if (ka == 0) {
            e.z_re.noalias() = e.Vinv_re * x;
            e.z_im.noalias() = e.Vinv_im * x;
        } else {
            Vector& xa = scan_xa_;
            xa.resize(N);
            xa.head(n) = x;
            for (Index j = 0; j < ka; ++j) {
                const Real w = le.aug_omegas[static_cast<Size>(j)];
                xa[n + 2 * j] = std::sin(w * t);
                xa[n + 2 * j + 1] = std::cos(w * t);
            }
            e.z_re.noalias() = e.Vinv_re * xa;
            e.z_im.noalias() = e.Vinv_im * xa;
        }
        z.resize(N);
        zdd.resize(N);
        for (Index k = 0; k < N; ++k) {
            z[k] = std::complex<Real>{e.z_re[k], e.z_im[k]};
            zdd[k] = e.lambda[k] * z[k] + e.w[k];
        }
        if (!pwl_sources_.empty()) {
            const auto m = static_cast<Index>(pwl_sources_.size());
            Vector& v = scan_v_;
            Vector& s = scan_s_;
            v.resize(m);
            s.resize(m);
            for (Index j = 0; j < m; ++j) {
                const auto [vj, sj] = pwl_value_slope_(pwl_sources_[static_cast<Size>(j)], t);
                v[j] = vj;
                s[j] = sj;
            }
            // the oscillator rows carry no source (exact_advance_state_into's padding)
            scan_c0_.setZero(N);
            scan_c1_.setZero(N);
            scan_c0_.head(n).noalias() = le.pwl_cols * v;
            scan_c1_.head(n).noalias() = le.pwl_cols * s;
            const Vector& c0 = scan_c0_;
            const Vector& c1 = scan_c1_;
            e.z_re.noalias() = e.Vinv_re * c0;
            e.z_im.noalias() = e.Vinv_im * c0;
            for (Index k = 0; k < N; ++k) zdd[k] += std::complex<Real>{e.z_re[k], e.z_im[k]};
            for (Index k = 0; k < N; ++k) zdd[k] *= e.lambda[k];
            e.z_re.noalias() = e.Vinv_re * c1;
            e.z_im.noalias() = e.Vinv_im * c1;
            for (Index k = 0; k < N; ++k) zdd[k] += std::complex<Real>{e.z_re[k], e.z_im[k]};
        } else {
            for (Index k = 0; k < N; ++k) zdd[k] *= e.lambda[k];
        }
        // pairs read by the scan only (kScanPairBound): their curvature bound with its margin
        if (e.scan_defect > Real{0}) zdd *= Real{1} + e.kappa * e.scan_defect;
        return &e;
    }

    /// The sine sources' direct share of node_pair_voltage(from, to, t, ·) in the
    /// current mode: v = R·x + … + o·u(t), u = (sin ωt, cos ωt) per oscillator pair
    /// (recover_osc's rows; empty without sine sources).
    [[nodiscard]] Vector node_pair_osc(Index from, Index to) const {
        ensure_current_resolved_();
        const LTIEntry& le = *current_entry_;
        const auto m = le.recover_osc.cols();
        Vector o = Vector::Zero(m);
        if (m == 0 || le.recover_from_b.rows() != le.recover_osc.rows()) return o;
        if (from >= 0) o += le.recover_osc.row(from).transpose();
        if (to >= 0) o -= le.recover_osc.row(to).transpose();
        return o;
    }

    mutable Vector scan_v_, scan_s_, scan_c0_, scan_c1_, scan_xa_;   // exact_scan_modes' work

    /// Output instants resolving the current mode's fast transient after
    /// an event at t_e (exact_fast_samples).
    void exact_fast_samples(Real t_e, Real h, std::vector<Real>& out, Real k = Real{8},
                            Real r_cut = Real{0}) const {
        ensure_current_resolved_();
        ensure_exact_built_(*current_entry_);
        pulsim::dsed::exact_fast_samples(current_entry_->exact, t_e, h, out, k, r_cut);
    }

    /// The largest |Im lambda| of the current mode's exact step (0 without eigenvalues).
    [[nodiscard]] Real exact_max_imag() const {
        ensure_current_resolved_();
        ensure_exact_built_(*current_entry_);
        const auto& l = current_entry_->exact.lambda;
        return l.size() ? l.imag().cwiseAbs().maxCoeff() : Real{0};
    }

    /// wave 60: the current mode's flow from (t, x) in its eigenbasis, for closed-form
    /// interval means of products (python/dsed_bindings.cpp, interval_sq): the modal
    /// coordinates z(s) of the augmented state solve z' = Λz + w0 + w1·s from z0, and
    /// the recovered vector is Re(P·z(s)) + an affine share of the sources (the caller
    /// fits that share at the interval's ends). P = [R, R_osc]·V, built per mode on
    /// first use. False (nothing written) without a tier-1 basis or with a gauge island
    /// (its centring is not linear).
    bool exact_modal_flow(Real t, const Vector& x, Eigen::VectorXcd& z0, Eigen::VectorXcd& w0,
                          Eigen::VectorXcd& w1, const Eigen::VectorXcd*& lam,
                          const Eigen::MatrixXcd*& P) const {
        ensure_current_resolved_();
        ensure_exact_built_(*current_entry_);
        const LTIEntry& e = *current_entry_;
        const auto n = x.size();
        const auto k = static_cast<Index>(e.aug_omegas.size());
        const auto m = e.recover_from_state.rows();
        if (!e.exact.valid || !e.exact.basis || !e.gauges.empty()
            || e.recover_from_state.cols() != n || e.exact.V_re.cols() != n + 2 * k
            || (k > 0 && (e.recover_osc.rows() != m || e.recover_osc.cols() != 2 * k)))
            return false;
        if (e.quad_P.rows() != m || e.quad_P.cols() != n + 2 * k) {
            DenseMatrix O = DenseMatrix::Zero(m, n + 2 * k);
            O.leftCols(n) = e.recover_from_state;
            if (k > 0) O.rightCols(2 * k) = e.recover_osc;
            e.quad_P.resize(m, n + 2 * k);
            e.quad_P.real() = O * e.exact.V_re;
            e.quad_P.imag() = O * e.exact.V_im;
        }
        const bool affine_step = fill_affine_(e, t, n, k);
        Vector xa(n + 2 * k);
        xa.head(n) = x;
        for (Index j = 0; j < k; ++j) {
            const Real w = e.aug_omegas[static_cast<Size>(j)];
            xa[n + 2 * j] = std::sin(w * t);
            xa[n + 2 * j + 1] = std::cos(w * t);
        }
        const auto cx = [&](const Vector& v) {
            Eigen::VectorXcd o(v.size());
            o.real() = e.exact.Vinv_re * v;
            o.imag() = e.exact.Vinv_im * v;
            return o;
        };
        z0 = cx(xa);
        w0 = e.exact.w;
        if (affine_step) {
            w0 += cx(pwl_c0_);
            w1 = cx(pwl_c1_);
        } else {
            w1 = Eigen::VectorXcd::Zero(n + 2 * k);
        }
        lam = &e.exact.lambda;
        P = &e.quad_P;
        return true;
    }

    /// The output-grid rule's step from (t, x) (exact_chord_step) on the
    /// augmented state: `tol` per circuit state, `rtol` for each oscillator
    /// state (amplitude 1: a sine source's own chord). h when the mode has no
    /// tier-1 basis (`bounded` = false). `w` holds the work arrays (no
    /// allocation once sized).
    [[nodiscard]] Real exact_output_step(Real t, const Vector& x, const Vector& tol,
                                         Real rtol, Real h, bool& bounded,
                                         ChordWork& w) const {
        ensure_current_resolved_();
        ensure_exact_built_(*current_entry_);
        const LTIEntry& e = *current_entry_;
        const auto n = x.size();
        const auto k = static_cast<Index>(e.aug_omegas.size());
        w.t = t;   // the basis-inconsistency floor's flow instant (exact_chord_step)
        w.xa.resize(n + 2 * k);
        w.ta.resize(n + 2 * k);
        w.xa.head(n) = x;
        w.ta.head(n) = tol;
        for (Index j = 0; j < k; ++j) {
            const Real om = e.aug_omegas[static_cast<Size>(j)];
            w.xa[n + 2 * j] = std::sin(om * t);
            w.xa[n + 2 * j + 1] = std::cos(om * t);
            w.ta[n + 2 * j] = w.ta[n + 2 * j + 1] = rtol;
        }
        // the recovered vector's rows too (the stored samples are it): y = R·x + R_osc·(s, c)
        // + the piecewise-linear sources' share (linear in τ: no chord error), so its chord
        // error is O·(the augmented state's), O = [R, R_osc], bounded in the same modal form
        if (w.ty.size() == e.recover_from_state.rows() && w.ty.size() > 0 && e.exact.valid
            && e.exact.basis) {
            if (e.exact.chord_P_re.rows() != n + 2 * k + w.ty.size()) {
                const auto m = w.ty.size();
                DenseMatrix O = DenseMatrix::Zero(n + 2 * k + m, n + 2 * k);
                O.topRows(n + 2 * k).setIdentity();
                O.bottomLeftCorner(m, n) = e.recover_from_state;
                if (k > 0 && e.recover_osc.rows() == m) O.bottomRightCorner(m, 2 * k) = e.recover_osc;
                e.exact.chord_P_re = O * e.exact.V_re;
                e.exact.chord_P_im = O * e.exact.V_im;
                e.exact.chord_M = O.cwiseAbs()
                                  * e.exact.V_re.binaryExpr(e.exact.V_im,
                                                            [](Real a, Real b) { return std::hypot(a, b); });
            }
            w.ta.conservativeResize(n + 2 * k + w.ty.size());
            w.ta.tail(w.ty.size()) = w.ty;   // floored in exact_chord_step (w.tyf)
        }
        if (pwl_sources_.empty()) {
            const Real d = exact_chord_step(e.exact, w.xa, nullptr, nullptr, w.ta, h, bounded, w);
            if (w.tyf.size() == w.ty.size()) w.ty = w.ty.cwiseMax(w.tyf);
            return d;
        }
        const auto m = static_cast<Index>(pwl_sources_.size());
        w.v.resize(m);
        w.s.resize(m);
        w.c0.setZero(n + 2 * k);
        w.c1.setZero(n + 2 * k);
        for (Index j = 0; j < m; ++j) {
            const auto [vj, sj] = pwl_value_slope_(pwl_sources_[static_cast<Size>(j)], t);
            w.v[j] = vj;
            w.s[j] = sj;
        }
        w.c0.head(n).noalias() = e.pwl_cols * w.v;
        w.c1.head(n).noalias() = e.pwl_cols * w.s;
        const Real d = exact_chord_step(e.exact, w.xa, &w.c0, &w.c1, w.ta, h, bounded, w);
        if (w.tyf.size() == w.ty.size()) w.ty = w.ty.cwiseMax(w.tyf);   // the deferral check's
        return d;
    }

    /// The current mode's settle length for decisions (exact_settle_length).
    [[nodiscard]] Real exact_settle_length(Real t_res) const {
        ensure_current_resolved_();
        ensure_exact_built_(*current_entry_);
        return pulsim::dsed::exact_settle_length(current_entry_->exact, t_res);
    }

    /// The current mode's propagator error per unit of state, as the
    /// propagator states it (exact_step_error).
    [[nodiscard]] Real exact_step_error() const {
        ensure_current_resolved_();
        ensure_exact_built_(*current_entry_);
        return pulsim::dsed::exact_step_error(current_entry_->exact);
    }

    /// The tier-1 bound's longest step (D2); the scheduler sets its
    /// dt_max. Changing it rebuilds the propagators lazily.
    void set_max_step(Real h) {
        if (h == h_max_) {
            return;
        }
        h_max_ = h;
        for (auto& [m, e] : mask_cache_) {
            e.exact_built = false;
            e.exact = ExactLTI{};
        }
        for (auto& [k, e] : cont_mask_cache_) {
            e.exact_built = false;
            e.exact = ExactLTI{};
        }
        pg_bytes_ = 0;   // the pairs went with the propagators
    }

    /// The run's length: tier 1's propagator_defect is stated over it
    /// (an eigenvalue error of a conserved mode grows with it). The
    /// scheduler sets t_end; changing it rebuilds the propagators lazily.
    void set_horizon(Real T) {
        if (T == horizon_) {
            return;
        }
        horizon_ = T;
        for (auto& [m, e] : mask_cache_) {
            e.exact_built = false;
            e.exact = ExactLTI{};
        }
        for (auto& [k, e] : cont_mask_cache_) {
            e.exact_built = false;
            e.exact = ExactLTI{};
        }
        pg_bytes_ = 0;   // the pairs went with the propagators
    }

    /// Consistent reinitialisation onto the current mode's slow
    /// manifold (event_projection.hpp), through the cached tier-1
    /// basis when there is one (no eigendecomposition per event).
    void project_slow(Real t, Vector& x, Real fast_threshold) const {
        ensure_current_resolved_();
        ensure_exact_built_(*current_entry_);
        const LTIEntry& e = *current_entry_;
        if (e.aug_omegas.empty() && pwl_sources_.empty()
            && exact_project_slow(e.exact, x, fast_threshold)) {
            return;
        }
        if (!has_dynamic_sources_) {
            e.slow_proj.project(e.A, e.b_constant, x, fast_threshold);
            return;
        }
        // b_vector(t)'s sum, into reused storage
        proj_b_.noalias() = e.b_constant + e.b_projection * build_time_varying_b_extra_(t);
        e.slow_proj.project(e.A, proj_b_, x, fast_threshold);
    }

    /// The slowest time constant of the cluster project_slow removes
    /// (modes with Re λ < −fast_threshold): 1 / min(−Re λ); 0 when none.
    [[nodiscard]] Real fast_cluster_tau(Real fast_threshold) const {
        ensure_current_resolved_();
        ensure_exact_built_(*current_entry_);
        const LTIEntry& e = *current_entry_;
        if (e.A.rows() == 0) return Real{0};   // no state (a resistive clipper): EigenSolver of 0x0 segfaults
        // the mode's own eigenvalues (once per mode); with sines they are the augmented
        // matrix's, A's plus the oscillators' ±iω (Re 0: never in the cluster). A dense
        // eigensolve only where the exact build has none (its eig failed)
        Eigen::VectorXcd dense;   // read in place: no copy per event on the default path
        if (e.exact.lambda.size() < e.A.rows()) dense = Eigen::EigenSolver<DenseMatrix>(e.A, false).eigenvalues();
        const Eigen::VectorXcd& lam = dense.size() ? dense : e.exact.lambda;
        Real slow = std::numeric_limits<Real>::infinity();
        for (Eigen::Index i = 0; i < lam.size(); ++i)
            if (lam[i].real() < -fast_threshold) slow = std::min(slow, -lam[i].real());
        return std::isfinite(slow) ? Real{1} / slow : Real{0};
    }

    /// Dependent states: project x onto the current mode's constraint
    /// K·x = k, weighted by the energy matrix E (C / L):
    ///   x⁺ = x − E⁻¹Kᵀλ,  λ = (K E⁻¹ Kᵀ)⁻¹ (K x − k),
    /// the closest consistent state in energy, which conserves the
    /// charge of a capacitor loop and the flux of an inductor cut-set;
    /// ΔW = ½ (Kx − k)ᵀ λ leaves the circuit. One record per direction
    /// of S = K E⁻¹ Kᵀ (its eigenvectors) whose residual is above
    /// round-off, each row scaled to a unit largest coefficient with its
    /// first state positive (λ in C or V·s). No-op without a constraint.
    void reinit_to_constraint(Real t, Vector& x) {
        ensure_current_resolved_();
        const LTIEntry& e = *current_entry_;
        const auto d = e.constraint_K.rows();
        if (d == 0 || x.size() != e.constraint_K.cols()) {
            return;
        }
        const DenseMatrix& K = e.constraint_K;
        const Eigen::LLT<DenseMatrix> el(e.energy_weight);
        if (el.info() != Eigen::Success) {
            // the extractor refuses a non-positive-definite weight; never project with one
            throw UnsupportedError(
                "dsed", "extraction", "", "",
                "dsed: the energy weight of a dependent-state mode is not positive "
                "definite (a coupling with |k| >= 1?): the projection is undefined. "
                "Use engine='pwl' or 'trbdf2'.");
        }
        const DenseMatrix EiKt = el.solve(K.transpose());
        const Eigen::SelfAdjointEigenSolver<DenseMatrix> es(K * EiKt);
        const DenseMatrix& Q = es.eigenvectors();
        const Vector r = Q.transpose() * (K * x - e.constraint_k);
        const Vector kq = Q.transpose() * e.constraint_k;
        const DenseMatrix Kq = Q.transpose() * K;
        const Vector x0 = x;
        // significance on the CIRCUIT's scale, not on the residue's own size: a
        // located zero of an ideal diode's current (1e-15 A left in a cut inductor)
        // is not an impulsive event and writes no record
        const auto sc = port_scale(t, x0);
        Vector xs(x0.size());
        for (Index i = 0; i < x0.size(); ++i)
            xs[i] = std::max(std::abs(x0[i]),
                             e.state_is_cap[static_cast<Size>(i)] ? sc.vscale : sc.iscale);
        std::vector<ReinitRecord> recs;
        for (Index j = 0; j < d; ++j) {
            const Real lam = r[j] / es.eigenvalues()[j];
            x.noalias() -= EiKt * Q.col(j) * lam;
            const Real scale = Kq.row(j).cwiseAbs().maxCoeff();
            const Real tol = Real{1e-9}
                * (Kq.row(j).cwiseAbs().dot(xs) + std::abs(kq[j]));
            if (!(std::abs(r[j]) > tol) || scale == Real{0}) {
                continue;
            }
            ReinitRecord rec;
            rec.t = t;
            Real sign = Real{0};
            bool caps = false, inds = false;
            for (Index i = 0; i < K.cols(); ++i) {
                if (std::abs(Kq(j, i)) <= Real{1e-9} * scale) continue;
                if (sign == Real{0}) sign = Kq(j, i) > 0 ? Real{1} : Real{-1};
                (e.state_is_cap[static_cast<Size>(i)] ? caps : inds) = true;
                if (static_cast<Size>(i) < e.state_labels.size())
                    rec.states.push_back(e.state_labels[static_cast<Size>(i)]);
            }
            rec.kind = caps && !inds ? "capacitor_loop"
                     : inds && !caps ? "cut_set" : "mixed";
            rec.devices = e.constraint_devices;
            rec.lambda = sign * scale * lam;
            rec.dW = Real{0.5} * r[j] * lam;
            if (caps && !inds) loop_charges_(rec, e, EiKt * Q.col(j) * (-lam));
            recs.push_back(std::move(rec));
        }
        const Real gap = (K * x - e.constraint_k).cwiseAbs().maxCoeff();
        for (auto& rec : recs) {
            rec.projection_gap = gap;
            reinit_log_.push_back(std::move(rec));
        }
    }

    /// rec.charges of a capacitor-loop record whose states jumped by `dx`: the charge
    /// KCL puts through each device (pwl::loop_charges, the implicit engines' rule),
    /// from the node voltages' jumps the recovery map gives (NaN: not a branch).
    /// Returns the work the voltage sources did on that charge, −Σ v_s·q_s [J] with
    /// v_s read from the node voltages `y` at the instant (no `y`, or an undecided
    /// charge: 0): a source in the loop delivers C·Δv in zero time at its own voltage.
    Real loop_charges_(ReinitRecord& rec, const LTIEntry& e, const Vector& dx,
                       const Vector* y = nullptr) const {
        if (e.recover_from_state.cols() != dx.size()) return Real{0};
        const Vector dv = e.recover_from_state * dx;
        auto vn = [&](Index n) { return n >= 0 && n < dv.size() ? dv[n] : Real{0}; };
        const auto q = pwl::loop_charges(graph_, pool_, current_mask(), [&](Index n) {
            Real s = 0;
            for (Index b = 0; b < graph_.num_branches(); ++b) {
                if (!pool_.is_registered(b) || pool_.kind_of(b) != pwl::DevicePool::StoredKind::Capacitor)
                    continue;
                const auto& br = graph_.branch(b);
                if (br.from != n && br.to != n) continue;
                const Real dq = pool_.capacitor_params(b).C * (vn(br.from) - vn(br.to));
                s += br.from == n ? dq : -dq;
            }
            return s;
        });
        for (const auto& nm : rec.devices) {
            Index b = 0;
            while (b < graph_.num_branches() && graph_.branch_name(b) != nm) ++b;
            rec.charges.push_back(b < graph_.num_branches() ? q[static_cast<Size>(b)]
                                                            : std::numeric_limits<Real>::quiet_NaN());
        }
        pwl::list_source_charges(&rec, &rec + 1, graph_, pool_, q);
        Real work = 0;
        for (Index b = 0; y != nullptr && b < graph_.num_branches(); ++b) {
            const Real c = q[static_cast<Size>(b)];
            if (!pool_.is_voltage_source(b) || !std::isfinite(c)) continue;
            const auto& br = graph_.branch(b);
            const auto at = [&](Index n) { return n >= 0 && n < y->size() ? (*y)[n] : Real{0}; };
            work -= (at(br.from) - at(br.to)) * c;
        }
        return work;
    }

    /// The start's projection, reported (F-S-4's leftover): a given state x0 that
    /// the start mode's settle / projection moved to x is a state jump at t like
    /// any other, so it gets a record (kind "start_projection", the moved states,
    /// dW = ½ΔᵀWΔ with Δ = x0 − x: the energy-weighted distance of the jump, which
    /// in the ideal limit is the energy the jump dissipates INCLUDING the sources'
    /// impulsive work, as for the dependent-state records above: an ideal 10 V
    /// closing onto 1 µF at 0 V loses ½CV²). Significant: a move above 1e-6 of
    /// max(|x0_i|, the circuit's scale of its kind, port_scale_state) -- not the
    /// dependent-state records' 1e-9: a start from rest that the projection only
    /// gives its g_off leakage (10 V · 1 nS = 1e-8 A in a 1 A circuit) needs no
    /// report, and writes none. Not written when the
    /// start already wrote dependent-state records (`mark`: the jump is reported).
    /// W: the mode's energy weight (every mode with coupled windings has one, mutual
    /// terms included), else diag(C, L), exact without coupling.
    /// A start whose jump is capacitor energy (inductors: under 1e-9 of dW) is a capacitor-loop closure at t like any
    /// other (a declared C_oss of 400 V across a switch that is ON at t = 0): the record
    /// names the ON switches / diodes the loop's charge went through and the sources
    /// (`devices`, `charges`, pwl::loop_charges) and, with `fast_threshold` (the
    /// projection's cut), each one's share of the energy (`energies`, split_collapse_),
    /// so the loss and charge readings from t = 0 hold the start transient as pwl's and
    /// trbdf2's do (S_hi of llc_half_bridge_zvs: 0.002 W -> 1.60 W). shortcut: the split
    /// is taken in the start's final mode, as if the whole move were one collapse there
    /// (a start whose settle changed the mask between projections keeps the right dW and
    /// charges, the shares are then approximate); upgrade with such a start.
    void record_start_projection(Real t, const Vector& x0, const Vector& x, std::size_t mark,
                                 Real fast_threshold = Real{0}) {
        if (reinit_log_.size() > mark || x0.size() != x.size()) return;
        ensure_current_resolved_();
        const LTIEntry& e = *current_entry_;
        const auto n = x.size();
        const auto sc = port_scale_state(x0);
        const Vector d = x0 - x;
        ReinitRecord rec;
        rec.t = t;
        rec.kind = "start_projection";
        for (Index i = 0; i < n; ++i) {
            const bool cap = static_cast<Size>(i) < e.state_is_cap.size() && e.state_is_cap[static_cast<Size>(i)];
            const Real xs = std::max(std::abs(x0[i]), cap ? sc.vscale : sc.iscale);
            if (!(std::abs(d[i]) > Real{1e-6} * xs)) continue;
            if (static_cast<Size>(i) < e.state_labels.size())
                rec.states.push_back(e.state_labels[static_cast<Size>(i)]);
            else
                rec.states.push_back("x" + std::to_string(i));
        }
        if (rec.states.empty()) return;
        if (e.energy_weight.rows() == n && e.energy_weight.cols() == n) {
            rec.dW = Real{0.5} * d.dot(e.energy_weight * d);
        } else {
            for (Index i = 0; i < n && static_cast<Size>(i) < e.state_mass.size(); ++i)
                rec.dW += Real{0.5} * e.state_mass[static_cast<Size>(i)] * d[i] * d[i];
        }
        rec.projection_gap = d.cwiseAbs().maxCoeff();
        // the inductor states' part of the jump's energy (the LLC reference's start also
        // gives L_r its 2.7 µA of leakage: 3.5e-16 J of 3.2e-5 J)
        Vector dl = d;
        for (Index i = 0; i < n; ++i)
            if (static_cast<Size>(i) < e.state_is_cap.size() && e.state_is_cap[static_cast<Size>(i)]) dl[i] = Real{0};
        Real dW_l = Real{0};
        if (e.energy_weight.rows() == n && e.energy_weight.cols() == n) {
            dW_l = Real{0.5} * dl.dot(e.energy_weight * dl);
        } else {
            for (Index i = 0; i < n && static_cast<Size>(i) < e.state_mass.size(); ++i)
                dW_l += Real{0.5} * e.state_mass[static_cast<Size>(i)] * dl[i] * dl[i];
        }
        if (dW_l <= Real{1e-9} * rec.dW) {   // a capacitor-loop closure
            Size k = 0;
            for (Index b = 0; b < graph_.num_branches(); ++b) {
                if (graph_.branch(b).kind != topology::BranchKind::Switch) continue;
                if (k < current_mask().size() && current_mask().get(k))
                    rec.devices.emplace_back(graph_.branch_name(b));
                ++k;
            }
            Size n_sw = rec.devices.size();
            loop_charges_(rec, e, x - x0);
            // the ON devices the charge did not go through are not part of the closure
            for (Size q = n_sw; q-- > 0 && rec.charges.size() == rec.devices.size();)
                if (rec.charges[q] == Real{0}) {
                    rec.devices.erase(rec.devices.begin() + static_cast<std::ptrdiff_t>(q));
                    rec.charges.erase(rec.charges.begin() + static_cast<std::ptrdiff_t>(q));
                    --n_sw;
                }
            if (n_sw == 0 || rec.charges.size() != rec.devices.size()) {
                rec.devices.clear();   // no switch carried it (a resistor did): caused by no device
                rec.charges.clear();
            } else if (fast_threshold > Real{0})
                split_collapse_(rec, e, t, x0, x, fast_threshold, std::numeric_limits<Real>::infinity());
        }
        reinit_log_.push_back(std::move(rec));
    }

    /// An event's slow-manifold projection that collapsed a fast mode carrying a real
    /// state (F-5-10: an inductor current interrupted into a switch's g_off, τ = L·g_off
    /// far below any step): the same impulse record as the fixed engine's restart rule.
    /// Kind by the moved states ("cut_set": inductors, "capacitor_loop": capacitors,
    /// "mixed"); devices: the switches / diodes whose state differs from `from` (the
    /// mask x was integrated in); dW = W(x0) − W(x), W = ½xᵀWx (the mode's energy
    /// weight, mutual terms included, else diag(C, L)): the energy the collapsed transient dissipated, so the
    /// run's ledger closes with it; lambda: the largest-energy moved state's mass·(x − x0)
    /// (V·s or C; shortcut: one state's, exact for a single-state cut or loop).
    /// Significant: a state moved by more than 1e-3 of max(|x0_i|, the circuit's scale
    /// of its kind) -- a DCM diode's located-zero residue (µA of an A-scale circuit) is
    /// no interruption and writes none. Rounds of one event that project the previous
    /// round's result add to its record; a round restarted from another state at that
    /// instant replaces it (its earlier rounds are not physics).
    /// `fast_threshold` (the projection's cut, 0: no per-device split) and `horizon` (the
    /// span x0 -> x took: infinite for a projection, the cut's length for an exact advance
    /// along the current mode up to a diode's reversal): split_collapse_.
    void record_event_projection(Real t, const Vector& x0, const Vector& x, const MaskT& from,
                                 Real fast_threshold = Real{0},
                                 Real horizon = std::numeric_limits<Real>::infinity()) {
        if (x0.size() != x.size()) return;
        if (x0 == x) {   // the common identity projection: nothing moved (still closes a restarted round)
            if (proj_rec_open_) {
                const bool restart = proj_rec_idx_ + 1 == proj_log_.size() && proj_log_.back().t == t
                                     && !(x0 == proj_rec_xout_);
                if (restart) { proj_log_.pop_back(); proj_rec_src_work_ = Real{0}; }
                proj_rec_open_ = !restart && proj_log_.size() && proj_log_.back().t == t;
            }
            return;
        }
        ensure_current_resolved_();
        const LTIEntry& e = *current_entry_;
        const auto n = x.size();
        const auto W = [&](const Vector& y) {
            if (e.energy_weight.rows() == n && e.energy_weight.cols() == n) return Real{0.5} * y.dot(e.energy_weight * y);
            Real w = 0;
            for (Index i = 0; i < n && static_cast<Size>(i) < e.state_mass.size(); ++i)
                w += Real{0.5} * e.state_mass[static_cast<Size>(i)] * y[i] * y[i];
            return w;
        };
        auto sc = port_scale_state(x0);
        // A collapse that removes more than 1e-6 of the stored energy (the 1e-3 amplitude
        // floor, squared) is an interruption whatever the circuit's vs·G current scale says:
        // its inductor currents are judged on the state's own largest current. The forward
        // converter's 3.15 A turn-off jump fell under 1e-3 of vs·g_on = 4800 A at 99 of 100
        // edges (3.7 W unbooked); a DCM diode's located-zero residue (µA) moves ~1e-17 of the
        // energy and stays out.
        const Real w0 = W(x0);
        if (w0 - W(x) > Real{1e-6} * w0) {
            sc.iscale = Real{0};
            for (Index i = 0; i < n && static_cast<Size>(i) < e.state_is_cap.size(); ++i)
                if (!e.state_is_cap[static_cast<Size>(i)]) sc.iscale = std::max(sc.iscale, std::abs(x0[i]));
        }
        ReinitRecord rec;
        rec.t = t;
        bool caps = false, inds = false;
        Real best = -1;
        for (Index i = 0; i < n; ++i) {
            const bool cap = static_cast<Size>(i) < e.state_is_cap.size() && e.state_is_cap[static_cast<Size>(i)];
            const Real d = x[i] - x0[i];
            if (!(std::abs(d) > Real{1e-3} * std::max(std::abs(x0[i]), cap ? sc.vscale : sc.iscale))) continue;
            (cap ? caps : inds) = true;
            rec.states.push_back(static_cast<Size>(i) < e.state_labels.size() ? e.state_labels[static_cast<Size>(i)]
                                 : static_cast<Size>(i) < e.state_row_indices.size()
                                     ? cache_.record_label_(e.state_row_indices[static_cast<Size>(i)])
                                     : "x" + std::to_string(i));
            const Real m = static_cast<Size>(i) < e.state_mass.size() ? e.state_mass[static_cast<Size>(i)] : Real{0};
            if (m * d * d > best) { best = m * d * d; rec.lambda = m * d; }
        }
        const bool chain = proj_rec_open_ && proj_rec_idx_ + 1 == proj_log_.size()
                           && proj_log_.back().t == t;
        const bool restart = chain && !(x0 == proj_rec_xout_);
        // the jump's volt-seconds at every node (res.avg of v(node) adds them): any
        // inductor move, a chained round under the floor too
        const Vector d = x - x0;
        bool moved_l = false;
        for (Index i = 0; i < n; ++i)
            moved_l = moved_l || (d[i] != Real{0} && !(static_cast<Size>(i) < e.state_is_cap.size() && e.state_is_cap[static_cast<Size>(i)]));
        if (moved_l && (chain || !rec.states.empty())) {
            const bool full = e.energy_weight.rows() == n && e.energy_weight.cols() == n;
            const Vector fx = full ? Vector(e.energy_weight * d) : Vector(d);
            pwl::set_node_areas(rec, graph_, pool_, current_mask(), [&](Index b) {
                const auto k = pool_.kind_of(b);
                if (k != pwl::DevicePool::StoredKind::Inductor) return std::numeric_limits<Real>::quiet_NaN();
                const Index bv = pool_.branch_var_id_for_inductor(b, graph_);
                for (Index j = 0; j < n; ++j) {
                    const auto ju = static_cast<Size>(j);
                    if (ju < e.state_is_cap.size() && !e.state_is_cap[ju] && ju < e.state_row_indices.size()
                        && e.state_row_indices[ju] == bv)
                        return full ? fx[j] : (ju < e.state_mass.size() ? e.state_mass[ju] : Real{0}) * d[j];
                }
                return std::numeric_limits<Real>::quiet_NaN();   // not a state: undecided
            });
        }
        const auto merge_areas = [&](ReinitRecord& last) {
            for (Size q = 0; q < rec.area_nodes.size(); ++q) {
                const auto it = std::find(last.area_nodes.begin(), last.area_nodes.end(), rec.area_nodes[q]);
                if (it == last.area_nodes.end()) {
                    last.area_nodes.push_back(rec.area_nodes[q]);
                    last.areas.push_back(rec.areas[q]);
                } else {
                    last.areas[static_cast<Size>(it - last.area_nodes.begin())] += rec.areas[q];
                }
            }
        };
        // a capacitor loop's charge through each device (pwl::loop_charges), over the whole
        // event: from the first round's x0 to this round's x (a multi-round event is one record)
        // ... and the work the loop's voltage sources did on it, which W(x0) − W(x) leaves
        // out: a half bridge's C_oss pair closed by its switch keeps its stored energy
        // (400 V moves from one 200 pF to the other) while the 400 V source pushes 80 nC
        // through the switch: 32 µJ dissipated, of which dW held 3.2e-11 J (and the switch's
        // loss summary with it; trbdf2 31.9993 µJ). shortcut: a "mixed" record (capacitors
        // and inductors moved) has no charges and keeps W(x0) − W(x); upgrade with a case.
        const auto set_charges = [&](ReinitRecord& r) {
            r.charges.clear();
            r.dW -= std::exchange(proj_rec_src_work_, Real{0});
            if (r.kind == "capacitor_loop") {
                Vector y(e.recover_from_state.rows());
                recover_full_into(t, x, y);
                proj_rec_src_work_ = loop_charges_(r, e, x - proj_rec_x0_, &y);
                r.dW += proj_rec_src_work_;
            }
        };
        const auto merge_split = [&](ReinitRecord& last) {
            if (!(fast_threshold > Real{0}) || !(rec.states.size() || chain)) return;
            if (!last.energy_devices.empty() && last.energies.empty()) return;   // inexact: booked whole
            ReinitRecord s;
            split_collapse_(s, e, t, x0, x, fast_threshold, horizon);
            for (Size q = 0; q < s.energy_devices.size(); ++q) {
                const auto it = std::find(last.energy_devices.begin(), last.energy_devices.end(),
                                          s.energy_devices[q]);
                if (it == last.energy_devices.end()) {
                    last.energy_devices.push_back(s.energy_devices[q]);
                    last.energies.push_back(s.energies[q]);
                } else {
                    last.energies[static_cast<Size>(it - last.energy_devices.begin())] += s.energies[q];
                }
            }
        };
        if (rec.states.empty()) {
            // a chained round below the significance floor still moved energy: the record is the
            // event's W(first x0) − W(last x) (the forward converter's 0.36 A secondary residue,
            // 1.3e-5 J, fell under the floor and was left out: 3.3 % of the event)
            if (chain && !restart) {
                proj_log_.back().dW += W(x0) - W(x);
                merge_split(proj_log_.back());
                merge_areas(proj_log_.back());
                set_charges(proj_log_.back());
            }
            if (restart) { proj_log_.pop_back(); proj_rec_src_work_ = Real{0}; }   // a round restarted from the held state moved nothing
            proj_rec_open_ = chain && !restart;
            if (proj_rec_open_) proj_rec_xout_ = x;
            return;
        }
        rec.kind = caps && !inds ? "capacitor_loop" : inds && !caps ? "cut_set" : "mixed";
        Size k = 0;
        for (Index b = 0; b < graph_.num_branches(); ++b) {
            if (graph_.branch(b).kind != topology::BranchKind::Switch) continue;
            if (k < from.size() && k < current_mask().size() && from.get(k) != current_mask().get(k))
                rec.devices.emplace_back(graph_.branch_name(b));
            ++k;
        }
        rec.dW = W(x0) - W(x);
        rec.projection_gap = (x - x0).cwiseAbs().maxCoeff();
        if (!chain || restart) proj_rec_x0_ = x0;
        if (chain) {
            ReinitRecord& last = proj_log_.back();
            if (!restart) {   // the next round of the same event: one record
                merge_areas(last);
                merge_split(last);
                last.dW += rec.dW;
                last.lambda += rec.lambda;
                last.projection_gap = std::max(last.projection_gap, rec.projection_gap);
                for (auto& s : rec.states)
                    if (std::find(last.states.begin(), last.states.end(), s) == last.states.end())
                        last.states.push_back(std::move(s));
                for (auto& s : rec.devices)
                    if (std::find(last.devices.begin(), last.devices.end(), s) == last.devices.end())
                        last.devices.push_back(std::move(s));
                if (last.kind != rec.kind) last.kind = "mixed";
            } else {
                merge_split(rec);
                last = std::move(rec);
                proj_rec_src_work_ = Real{0};   // a new record: no source work in its dW yet
            }
        } else {
            merge_split(rec);
            proj_log_.push_back(std::move(rec));
            proj_rec_src_work_ = Real{0};
        }
        set_charges(proj_log_.back());
        proj_rec_open_ = true;
        proj_rec_idx_ = proj_log_.size() - 1;
        proj_rec_xout_ = x;
    }

    /// The open record of this event carries a per-device split.
    [[nodiscard]] bool has_open_split() const noexcept {
        return proj_rec_open_ && proj_rec_idx_ + 1 == proj_log_.size() && !proj_log_.back().energies.empty();
    }
    /// The scheduler found a diode law broken along the split's collapse: the split is
    /// dropped (dW is booked whole to the cause) and `energy_devices` (with `energies`
    /// empty) names the devices whose share is not exact.
    void mark_event_split_inexact() {
        if (!proj_rec_open_ || proj_rec_idx_ + 1 != proj_log_.size()) return;
        auto& r = proj_log_.back();
        r.energies.clear();
        if (r.energy_devices.empty()) r.energy_devices = r.devices;
    }

    /// Each conductance switch / diode's share of a collapsed transient x0 -> x in the
    /// current mode `e`: the energy its law g·v·(v − v_off) took above the collapsed
    /// state's, E_d = g ∫ v_f² + (2 v_s − v_off) v_f dt over [0, horizon], where
    /// v_f(t) = Σ_j a_j e^{λ_j t} is the device voltage of the fast modes (Re λ_j <
    /// −fast_threshold) and v_s its value at the collapsed state. Closed form in the
    /// eigenbasis, cross terms between modes included: Σ_jk a_j a_k I(λ_j + λ_k) +
    /// (2 v_s − v_off) Σ_j a_j I(λ_j), I(μ) = (e^{μT} − 1)/μ. The fast amplitudes come
    /// from x0 − x = Σ_j v_j δ_j (1 − e^{λ_j T}) (T = ∞: the projection's jump). A
    /// flyback's leakage collapse splits 39.15 uJ / 32.19 uJ between its switch and
    /// rectifier, the diode's 10 % from the cross term; booking it whole to the switch
    /// read the rectifier 2.4 % low. Slow modes are frozen over the span. shortcut:
    /// resistors and branch-form elements get no share (the record's cause keeps the
    /// rest of dW); upgrade if a snubber resistor takes a real part of a collapse.
    void split_collapse_(ReinitRecord& out, const LTIEntry& e, Real t, const Vector& x0,
                         const Vector& x, Real fast_threshold, Real horizon) const {
        using C = std::complex<Real>;
        const auto n = x.size();
        if (n == 0 || e.A.rows() != n || e.recover_from_state.cols() != n) return;
        if (!e.slow_proj.basis(e.A)) return;   // A is fixed per mode: decomposed once
        const Eigen::VectorXcd& lam = e.slow_proj.lambda();
        const Eigen::MatrixXcd& V = e.slow_proj.vectors();
        const auto& lu = e.slow_proj.lu();
        const bool inf = !std::isfinite(horizon);
        const Eigen::VectorXcd dz = lu.solve(Eigen::VectorXcd((x0 - x).cast<C>()));
        Eigen::VectorXcd delta = Eigen::VectorXcd::Zero(n);
        for (Index j = 0; j < n; ++j)
            if (lam[j].real() < -fast_threshold)
                delta[j] = inf ? dz[j] : dz[j] / (C{1} - std::exp(lam[j] * horizon));
        if (delta.isZero(0)) return;
        const auto I = [&](C mu) { return inf ? -C{1} / mu : (std::exp(mu * horizon) - C{1}) / mu; };
        const Vector xp = x0 - (V * delta).real();   // the collapsed state
        // a projection's remaining modes move during the collapse: x_s(t) − x_p =
        // Σ_k v_k u_k (e^{λ_k t} − 1)/λ_k with u = V⁻¹ ẋ_s(0) (non-fast k). Frozen, the
        // flyback's 195 ps magnetizing tail under its 5 ps collapse put 0.27 % of the
        // rectifier's loss in the switch. (A finite span is a few fast τ: kept frozen.)
        Eigen::VectorXcd u = Eigen::VectorXcd::Zero(n);
        if (inf) {
            Vector xdot = e.A * xp + e.b_constant;
            if (has_dynamic_sources_) xdot.noalias() += e.b_projection * build_time_varying_b_extra_(t);
            u = lu.solve(Eigen::VectorXcd(xdot.cast<C>()));
            for (Index k = 0; k < n; ++k)
                if (lam[k].real() < -fast_threshold || lam[k] == C{0}) u[k] = C{0};
        }
        Vector yp(e.recover_from_state.rows());
        recover_full_into(t, xp, yp);
        const auto vn = [&](Index i) { return i >= 0 && i < yp.size() ? yp[i] : Real{0}; };
        Size k = 0;
        for (Index b = 0; b < graph_.num_branches(); ++b) {
            if (graph_.branch(b).kind != topology::BranchKind::Switch) continue;
            const Size bit = k++;
            if (!pool_.is_registered(b) || pool_.is_branch_form(b) || bit >= current_mask().size()) continue;
            const bool on = current_mask().get(bit);
            Real g = 0, voff = 0;
            const auto kind = pool_.kind_of(b);
            if (kind == pwl::DevicePool::StoredKind::Diode) {
                const auto& p = pool_.diode_params(b);
                g = on ? p.g_on : p.g_off;
                voff = on ? p.V_f : Real{0};
            } else if (kind == pwl::DevicePool::StoredKind::Switch) {
                g = on ? pool_.switch_g_on(b) : pool_.switch_g_off(b);
            } else {
                continue;
            }
            if (!(g > Real{0}) || !std::isfinite(g)) continue;
            const auto& br = graph_.branch(b);
            const Real vs = vn(br.from) - vn(br.to);
            Eigen::RowVectorXd c = Eigen::RowVectorXd::Zero(n);
            if (br.from >= 0 && br.from < e.recover_from_state.rows()) c += e.recover_from_state.row(br.from);
            if (br.to >= 0 && br.to < e.recover_from_state.rows()) c -= e.recover_from_state.row(br.to);
            const Eigen::VectorXcd cv = (c.cast<C>() * V).transpose();
            const Eigen::VectorXcd a = cv.cwiseProduct(delta);
            const Eigen::VectorXcd sl = cv.cwiseProduct(u);
            C quad{0}, lin{0}, drift{0};
            for (Index j = 0; j < n; ++j) {
                if (a[j] == C{0}) continue;
                lin += a[j] * I(lam[j]);
                for (Index m = 0; m < n; ++m) {
                    if (a[m] != C{0}) quad += a[j] * a[m] * I(lam[j] + lam[m]);
                    // ∫ e^{λ_j t} (e^{λ_m t} − 1)/λ_m dt over [0, ∞)
                    if (sl[m] != C{0}) drift += a[j] * sl[m] / (lam[j] * (lam[j] + lam[m]));
                }
            }
            const Real E = g * (quad + (Real{2} * vs - voff) * lin + Real{2} * drift).real();
            if (E == Real{0} || !std::isfinite(E)) continue;
            out.energy_devices.emplace_back(graph_.branch_name(b));
            out.energies.push_back(E);
        }
    }

    /// A new event's decision: its projection rounds start a record of their own.
    void close_event_projection() noexcept { proj_rec_open_ = false; }

    /// Records so far, and dropping those of a projection the scheduler
    /// undid (it restored the pre-event state and projects again).
    [[nodiscard]] std::size_t reinit_log_size() const noexcept { return reinit_log_.size(); }
    [[nodiscard]] const std::vector<ReinitRecord>& reinit_log() const noexcept { return reinit_log_; }
    /// record_event_projection's records so far (the exact loss port books their dW).
    [[nodiscard]] const std::vector<ReinitRecord>& projection_log() const noexcept { return proj_log_; }
    void truncate_reinit_log(std::size_t n) {
        if (n < reinit_log_.size()) reinit_log_.resize(n);
    }

    /// The run's records, handed over (the log starts empty again).
    [[nodiscard]] std::vector<ReinitRecord> take_reinit_log() {
        // the projection records apart (their own log: the settle reads reinit_log_'s
        // size as "this round wrote a dependent-state jump"), merged by time
        proj_rec_open_ = false;
        proj_rec_src_work_ = Real{0};
        std::vector<ReinitRecord> out = std::exchange(reinit_log_, {});
        if (!proj_log_.empty()) {
            const auto mid = static_cast<std::ptrdiff_t>(out.size());
            out.insert(out.end(), std::make_move_iterator(proj_log_.begin()),
                       std::make_move_iterator(proj_log_.end()));
            proj_log_.clear();
            std::inplace_merge(out.begin(), out.begin() + mid, out.end(),
                               [](const ReinitRecord& a, const ReinitRecord& b) { return a.t < b.t; });
        }
        return out;
    }

    /// D5 — builder initial conditions (`c0=` / `i0=` / set_initial,
    /// by branch id: CircuitBuilder::initial_conditions()) on the
    /// reduced state of the CURRENT mask. An inductor state takes its
    /// branch current. The capacitor states minimise
    /// Σ C_k·(v_k(x) − c0_k)² over the capacitors that declared a value
    /// (v_k = the branch voltage v_from − v_to, a floating capacitor
    /// included): exact when the declared values are consistent, the
    /// charge-conserving projection when a capacitor loop makes them
    /// inconsistent (1 µF at 10 V ∥ 3 µF at 2 V → 4 V); an undeclared
    /// capacitor is free (minimum-norm). Returns the state and the
    /// largest |v_k(x) − c0_k| (0 when consistent).
    [[nodiscard]] std::pair<Vector, Real> reduced_initial_state(
        const std::unordered_map<Index, Real>& ics) const {
        ensure_current_resolved_();
        const LTIEntry& e = *current_entry_;
        const auto n = e.A.rows();
        Vector xs = Vector::Zero(n);
        std::vector<Index> cap_states;
        for (Index j = 0; j < n; ++j) {
            if (e.state_is_cap[static_cast<Size>(j)]) {
                cap_states.push_back(j);
            }
        }
        struct CapRow { Index from, to; Real C, c0; };
        std::vector<CapRow> caps;
        for (const auto& [bid, value] : ics) {
            if (bid < 0 || bid >= graph_.num_branches()
                || !pool_.is_registered(bid)) {
                continue;
            }
            const auto k = pool_.kind_of(bid);
            if (k == pwl::DevicePool::StoredKind::Inductor) {
                const Index bv = pool_.branch_var_id_for_inductor(bid, graph_);
                for (Index j = 0; j < n; ++j) {
                    const auto ju = static_cast<Size>(j);
                    if (!e.state_is_cap[ju] && e.state_row_indices[ju] == bv) {
                        xs[j] = value;
                    }
                }
            } else if (k == pwl::DevicePool::StoredKind::Capacitor) {
                const auto& br = graph_.branch(bid);
                caps.push_back({br.from, br.to,
                                pool_.capacitor_params(bid).C, value});
            }
        }
        const auto m = static_cast<Index>(caps.size());
        const auto nc = static_cast<Index>(cap_states.size());
        if (m == 0 || nc == 0) {
            if (has_continuous() && cont_rt_.sg->n_states() > 0) {
                const auto n_cs = static_cast<Index>(cont_rt_.sg->n_states());
                if (xs.size() >= n_cs) xs.tail(n_cs) = cont_rt_.xc_n;
            }
            return {xs, Real{0}};
        }
        // v_k(x) is affine in x: v_k = c_k + Σ_j r_kj·x_j.
        DenseMatrix Mw(m, nc);
        Vector rw(m), c(m);
        for (Index k = 0; k < m; ++k) {
            const auto& cp = caps[static_cast<Size>(k)];
            c[k] = node_pair_voltage(cp.from, cp.to, Real{0}, xs);
        }
        for (Index jj = 0; jj < nc; ++jj) {
            Vector xp = xs;
            xp[cap_states[static_cast<Size>(jj)]] += Real{1};
            for (Index k = 0; k < m; ++k) {
                const auto& cp = caps[static_cast<Size>(k)];
                Mw(k, jj) = (node_pair_voltage(cp.from, cp.to, Real{0}, xp)
                             - c[k]) * std::sqrt(cp.C);
            }
        }
        for (Index k = 0; k < m; ++k) {
            const auto& cp = caps[static_cast<Size>(k)];
            rw[k] = (cp.c0 - c[k]) * std::sqrt(cp.C);
        }
        const Vector y = Mw.completeOrthogonalDecomposition().solve(rw);
        for (Index jj = 0; jj < nc; ++jj) {
            xs[cap_states[static_cast<Size>(jj)]] = y[jj];
        }
        Real adj = Real{0};
        for (const auto& cp : caps) {
            adj = std::max(adj, std::abs(
                node_pair_voltage(cp.from, cp.to, Real{0}, xs) - cp.c0));
        }
        if (has_continuous() && cont_rt_.sg->n_states() > 0) {
            const auto n_cs = static_cast<Index>(cont_rt_.sg->n_states());
            if (xs.size() >= n_cs) xs.tail(n_cs) = cont_rt_.xc_n;
        }
        return {xs, adj};
    }

    /// Largest |node voltage| at (t, x): the voltage scale of the
    /// scheduler's zero band.
    [[nodiscard]] Real max_node_voltage(Real t, const Vector& x) const {
        Real m = Real{0};
        for (Index n = 0; n < graph_.num_nodes(); ++n) {
            m = std::max(m, std::abs(node_pair_voltage(n, -1, t, x)));
        }
        return m;
    }

    /// The full MNA vector (recover_full) written into `out`.
    void recover_full_into(Real t, const Vector& x,
                           Eigen::Ref<Vector> out, Real left_by = Real{0}) const {
        const LTIEntry* ep = plain_entry_;
        if (ep == nullptr) [[unlikely]] {
            recover_full_into_slow_(t, x, out, left_by);
            return;
        }
        recover_plain_into_(*ep, t, x, out, left_by);
    }

    /// `m` has a gauge island (D10, DECISIONS F14).
    /// A query: a mask the structural pass refuses has none (the caller's own
    /// path meets that refusal where it did before).
    [[nodiscard]] bool mask_has_gauge(const MaskT& m) const {
        try {
            return !cache_.gauge_islands(m).empty();
        } catch (const UnsupportedError&) {
            return false;
        }
    }

    /// The circuit can have a gauge island (a branch-form diode with g_off = 0).
    [[nodiscard]] bool gauge_capable() const noexcept { return cache_.gauge_islands_enabled(); }

    /// The current mode's gauge islands (empty: none). Readers of the recovery rows
    /// (recover_from_state / recover_const) see the PINNED island: they test this.
    [[nodiscard]] const std::vector<pwl::GaugeIsland>& current_gauges() const {
        ensure_current_resolved_();
        return current_entry_->gauges;
    }

    /// Mode string -> island node names, for every mode of the run that had
    /// a gauge island (diagnostics['gauge_nodes']).
    [[nodiscard]] const std::map<std::string, std::vector<std::string>>&
    gauge_nodes() const noexcept { return gauge_nodes_; }

    /// One row per visited mask: the propagator tier, κ₂ and the
    /// reason for any tier other than 1 (D10).
    struct ExactReportRow {
        MaskT mask;
        int tier;
        Real kappa;
        Real norm_Ah;
        std::string reason;
        Real defect;
        Real backward;
        int refined;
        bool balanced;
        Real pade_defect;
        // 15.2 (D13): the route; n and nnz of the augmented matrix, the action's
        // steps and matvecs taken (0 off tier 4)
        ExactRoute route;
        Eigen::Index n_aug;
        Eigen::Index nnz_aug;
        std::size_t action_steps;
        std::size_t action_matvecs;
    };
    [[nodiscard]] std::vector<ExactReportRow> exact_report() const {
        std::vector<ExactReportRow> rows;
        for (const auto& [m, e] : mask_cache_) {
            if (e.exact_built) {
                rows.push_back({m, e.exact.tier, e.exact.kappa,
                                e.exact.norm_A1 * h_max_,
                                e.exact.reason, e.exact.defect, e.exact.backward,
                                e.exact.refined, e.exact.balanced,
                                e.exact.pade_defect, e.route, e.A.rows() + 1,
                                e.exact.action ? e.exact.action->A.nonZeros() : Eigen::Index{0},
                                e.exact.action_steps,
                                e.exact.action ? e.exact.action->matvecs : std::size_t{0}});
            }
        }
        return rows;
    }
    /// Eigendecompositions built, Padé exponentials evaluated, Padé
    /// cache hits — summed over the visited masks.
    [[nodiscard]] std::size_t n_eig() const noexcept { return n_eig_; }
    /// Wall time spent building propagators (eig, pair judgement, Padé setup).
    [[nodiscard]] Real build_seconds() const noexcept { return build_seconds_; }
    [[nodiscard]] std::size_t n_pade() const {
        std::size_t s = 0;
        for (const auto& [m, e] : mask_cache_) s += e.exact.n_pade;
        return s;
    }
    [[nodiscard]] std::size_t n_pade_hits() const {
        std::size_t s = 0;
        for (const auto& [m, e] : mask_cache_) s += e.exact.n_pade_hits;
        return s;
    }

    /// v2.0 Phase 3 item 5 — the FULL MNA vector at time `t`,
    /// reconstructed from the reduced state under the CURRENT mask:
    /// node voltages first, then source and inductor branch
    /// currents, in exactly the pwl engine's row layout. This is
    /// what makes `result.v('sw_node')` — the most-probed waveform
    /// in power electronics — recoverable from a dsed run.
    [[nodiscard]] Vector recover_full(Real t, const Vector& x) const {
        const LTIEntry* ep = plain_entry_;
        bool gauge = false;
        if (ep == nullptr) [[unlikely]] {
            ensure_current_resolved_();
            ep = current_entry_;
            gauge = !ep->gauges.empty();
        }
        const LTIEntry& e = *ep;
        Vector full(e.recover_from_state.rows());
        recover_sums_(e, t, x, full);
        if (gauge) gauge_centre_(e, full);
        return full;
    }

    /// A stored row rounded once from the mode's double-double map (wave 71): where the
    /// mode's reduction was refined or its map sum can lose digits, `out` (the plain recovery at (t, x), sources read
    /// `left_by` to the left) is replaced by (R + R_lo)·x + (r + r_lo) + (R_b + R_b_lo)·b(t),
    /// every product and sum error-free and the total rounded once. The plain sums cancel
    /// 1/g_off-sized entries (an inductor cut-set held by g_off: 20 A·1e9 V/A down to 36 V),
    /// which left ±2e-6 V on a node and, times g_on = 1 kS, 2 mA on the current of an ON
    /// diode (psfb_full_bridge_zvs: KCL at the rectifier node 2.1e-3 A; 3e-11 A with this).
    /// False (row untouched) in any other mode, with a gauge island or a ramp source.
    /// Only the stored rows read it: the guards and the propagation keep the plain map.
    bool refine_full_into(Real t, const Vector& x, Eigen::Ref<Vector> out,
                          Real left_by = Real{0}) const {
        const LTIEntry* ep = plain_entry_;
        if (ep == nullptr) {
            ensure_current_resolved_();
            ep = current_entry_;
        }
        const LTIEntry& e = *ep;
        const auto m = e.recover_from_state.rows();
        const auto n = e.recover_from_state.cols();
        if (e.recover_from_state_lo.rows() != m || e.recover_from_state_lo.cols() != n || n == 0
            || e.recover_const_lo.size() != m || e.recover_from_b_lo.rows() != m
            || e.recover_from_b_lo.cols() != e.recover_from_b.cols() || !e.gauges.empty()
            || e.has_cont_time_ramp || x.size() != n || out.size() != m)
            return false;
        const Vector* b = has_dynamic_sources_ ? &build_time_varying_b_extra_(t, left_by) : nullptr;
        if (b != nullptr && b->size() != e.recover_from_b.cols()) return false;
        const auto acc = [](Real& s, Real& c, Real a, Real v) {   // s + c += a·v, error-free
            const Real p = a * v;
            const Real pe = std::fma(a, v, -p);
            const Real u = s + p;
            const Real bp = u - s;
            c += (s - (u - bp)) + (p - bp) + pe;
            s = u;
        };
        for (Eigen::Index i = 0; i < m; ++i) {
            Real s = e.recover_const[i], c = e.recover_const_lo[i];
            for (Eigen::Index j = 0; j < n; ++j) {
                acc(s, c, e.recover_from_state(i, j), x[j]);
                c += e.recover_from_state_lo(i, j) * x[j];
            }
            if (b != nullptr) {
                for (Eigen::Index k = 0; k < b->size(); ++k) {
                    const Real v = (*b)[k];
                    if (v == Real{0}) continue;
                    acc(s, c, e.recover_from_b(i, k), v);
                    c += e.recover_from_b_lo(i, k) * v;
                }
            }
            out[i] = s + c;
        }
        return true;
    }

    /// recover_full written into `out` (sized n_mna) with recover_full's own
    /// sums, bit for bit: recover_full_into adds the source share inside its
    /// product and so rounds differently on a circuit with time-varying sources.
    void recover_full_as_into(Real t, const Vector& x, Eigen::Ref<Vector> out) const {
        ensure_current_resolved_();
        recover_sums_(*current_entry_, t, x, out);
        if (!current_entry_->gauges.empty()) gauge_centre_(*current_entry_, out);
    }

    /// The current mask's recovery map (x_full = R·x + r, DC sources)
    /// and energy scale √m per state: period_integrals.hpp reads the
    /// observables and the modal basis of a mode from them.
    [[nodiscard]] const DenseMatrix& recover_from_state() const {
        ensure_current_resolved_();
        return current_entry_->recover_from_state;
    }
    [[nodiscard]] const Vector& recover_const() const {
        ensure_current_resolved_();
        return current_entry_->recover_const;
    }
    /// The current mask's map low parts as refine_full_into reads them (R_lo, r_lo), or
    /// nulls where the stored rows read the plain map (no low parts, a gauge island, a ramp).
    [[nodiscard]] std::pair<const DenseMatrix*, const Vector*> recover_lo() const {
        ensure_current_resolved_();
        const LTIEntry& e = *current_entry_;
        if (e.recover_from_state_lo.size() == 0 || !e.gauges.empty() || e.has_cont_time_ramp)
            return {nullptr, nullptr};
        return {&e.recover_from_state_lo, &e.recover_const_lo};
    }
    [[nodiscard]] Vector energy_scale() const {
        ensure_current_resolved_();
        return energy_scale_(*current_entry_, 0);
    }
    /// The current mask's reduced input of a unit current INTO MNA node
    /// `node` (b_projection of the -1 stamp solver::LossTracker::inject
    /// writes), and the largest instantaneous response of an MNA unknown to
    /// it of a NODE voltage (recover_from_b's node rows): 0 when every node
    /// reads it through the states. (A branch current, e.g. a source holding
    /// the far end of a capacitor, does respond at once: C·dv/dt.)
    [[nodiscard]] std::pair<Vector, Real> node_current_input(Index node) const {
        ensure_current_resolved_();
        const auto& e = *current_entry_;
        const Index nn = static_cast<Index>(graph_.num_nodes());
        return {-e.b_projection.col(node),
                e.recover_from_b.col(node).head(nn).cwiseAbs().maxCoeff()};
    }
    /// The scale `node_current_input`'s response is judged against.
    [[nodiscard]] Real recover_from_b_scale() const {
        ensure_current_resolved_();
        const auto& r = current_entry_->recover_from_b;
        return r.size() > 0 ? r.cwiseAbs().maxCoeff() : Real{0};
    }

    /// The graph / pool this adapter was built over — the diode
    /// predicate derivation (v2.0 Phase 3) runs its census on the
    /// same objects so the two engines cannot drift.
    [[nodiscard]] const topology::Graph& graph() const noexcept {
        return graph_;
    }
    [[nodiscard]] const pwl::DevicePool& pool() const noexcept {
        return pool_;
    }

    /// Injective, dense mode id for `mask` (Phase-0 fix #5).
    ///
    /// First-seen masks get sequential ids (0, 1, 2, …), interned in
    /// an exact-mask map — no hashing-to-int32 collision is possible,
    /// so StiffnessDetector's per-mode λ_max cache can never alias
    /// two different topologies. Preferred over the free-function
    /// `mode_id_of` by `resolve_mode_id` (scheduler_auto.hpp).
    [[nodiscard]] int mode_id(const MaskT& m) const {
        const auto next = static_cast<int>(mode_ids_.size());
        return mode_ids_.try_emplace(m, next).first->second;
    }

    /// add-variable-nominal-and-units 2.2: declared nominals (empty: the
    /// undeclared path). No consumer yet.
    solver::NominalView nominal{};

private:
    // -----------------------------------------------------------------

    /// STRUCTURAL detection of time-varying sources (Phase-0 fix #3).
    ///
    /// The previous implementation probed `compute_*_b_extra` at
    /// t = 0 and t = 1 µs and declared the circuit DC-only when both
    /// norms were zero. That is a correctness trap, not an
    /// optimisation: a pulse source with `delay > 1 µs` (zero at
    /// both probe instants) was classified as "no dynamic sources"
    /// and silently dropped from the ENTIRE run — the worst kind of
    /// wrong answer. Deciding structurally from the device pool has
    /// zero false negatives and is cheaper than two full b_extra
    /// builds.
    [[nodiscard]] bool detect_dynamic_sources_() const {
        if (b_extra_fn_) return true;
        using K = pwl::DevicePool::StoredKind;
        const auto n_branches = graph_.num_branches();
        for (Index b_id = 0; b_id < n_branches; ++b_id) {
            K kind;
            try {
                kind = pool_.kind_of(b_id);
            } catch (const std::out_of_range&) {
                // Branch present in the graph but not registered in
                // the pool (raw-graph construction paths). It cannot
                // contribute a time-varying b_extra overlay.
                continue;
            }
            if (kind == K::PWMVoltageSource ||
                kind == K::SineVoltageSource ||
                kind == K::PulseVoltageSource ||
                sources::is_current_waveform(kind)) {
                return true;
            }
        }
        return false;
    }

    /// Build the exact stepper on demand (v2.0 Phase 3 item 4).
    /// `exact.valid` stays false — with the flag set — when the
    /// circuit's sources rule it out or the eigenbasis is
    /// defective; callers fall back to the numeric path either way.
    /// D's diagonal: √m per state, then `n_aug` unit entries for the
    /// sine oscillator sub-state.
    [[nodiscard]] static Vector energy_scale_(const LTIEntry& entry,
                                              Index n_aug) {
        const auto n = entry.A.rows();
        Vector d = Vector::Ones(n + n_aug);
        if (static_cast<Index>(entry.state_mass.size()) == n) {
            for (Index i = 0; i < n; ++i) {
                d[i] = std::sqrt(std::abs(
                    entry.state_mass[static_cast<Size>(i)]));
            }
        }
        return d;
    }

    void ensure_exact_built_(LTIEntry& entry) const {
        if (entry.exact_built) {
            return;
        }
        const auto t0 = std::chrono::steady_clock::now();
        ensure_exact_built_impl_(entry);
        if (passive_guard_()) {
            if (auto why = passive_mode_violation(entry, horizon_); !why.first.empty())
                throw UnsupportedError(
                    "dsed", "extraction", why.first, "",
                    "dsed: the reduced state equation of switch mask " + current_mask_.to_string()
                        + " creates energy in a circuit that has no element able to: " + why.second
                        + ". The mode's reduction lost its accuracy (an ill-conditioned algebraic "
                        "block: a node group joined by a large g_on and tied to the rest by a far "
                        "smaller conductance, with an inductor cut-set or a floating group in the "
                        "same mode); the run is refused rather than integrated with it. Lower g_on "
                        "or raise the tie's conductance, or use engine='pwl' or 'trbdf2'.");
        }
        build_seconds_ += std::chrono::duration<Real>(std::chrono::steady_clock::now() - t0).count();
    }

    /// Second line of defence behind the reduction's refinement (pwl/cache.hpp, the general
    /// path): a mode of R, L, C, ideal switches / diodes, independent sources and ideal
    /// transformers cannot create energy, so xᵀ·W·A·x <= 0 for every x on its constraint
    /// (K·x = 0; W: the energy weight). Two readings of that, at mode build only:
    ///  - a state i outside every constraint (K's column i is zero) has (W·A)_ii <= 0: a
    ///    capacitor's driving-point conductance is not negative (O(n) per state);
    ///  - an eigenvector v of A with Re λ > 0 has Re(vᴴ·W·A·v) <= 0 (read only for such an
    ///    eigenvalue: none in a healthy mode, so the scan of λ is the whole cost).
    /// Judged beyond the reduction's round-off (1e-9 of the row scales it is accurate to)
    /// and only when the growth over the run's horizon is above 1e-6 (a rate that cannot
    /// show in the run is not refused). An unrefined rank-deficient reduction gave an ideal
    /// LLC's 100 µF output capacitor +116 S for −0.2 S: 6277 V for 28.5 V, silently.
    /// Blind spot: a wrong NEGATIVE draw (−111 S for −0.2 S: the capacitor empties 555×
    /// too fast, also silent) passes both; only the reduction's own accuracy covers it.
    /// Returns {state label, sentence}, empty when the mode is clean.
public:
    [[nodiscard]] static std::pair<std::string, std::string> passive_mode_violation(
        const LTIEntry& e, Real horizon) {
        const auto n = e.A.rows();
        if (n == 0 || e.A.cols() != n) return {};
        const Real T = horizon > Real{0} ? horizon : std::numeric_limits<Real>::infinity();
        DenseMatrix W = e.energy_weight;
        if (W.rows() != n || W.cols() != n) {
            if (static_cast<Index>(e.state_mass.size()) != n) return {};
            W = DenseMatrix::Zero(n, n);
            for (Index i = 0; i < n; ++i) W(i, i) = std::abs(e.state_mass[static_cast<Size>(i)]);
        }
        const auto label = [&](Index i) {
            return static_cast<Size>(i) < e.state_labels.size() ? e.state_labels[static_cast<Size>(i)]
                                                                : "x" + std::to_string(i);
        };
        const bool has_k = e.constraint_K.rows() > 0 && e.constraint_K.cols() == n;
        const Vector rmax = e.A.cwiseAbs().rowwise().maxCoeff();
        const Vector wr = W.cwiseAbs() * rmax;   // Σ_k |W_ik|·max_j |A_kj|
        for (Index i = 0; i < n; ++i) {
            if (!(W(i, i) > Real{0}) || (has_k && !e.constraint_K.col(i).isZero(Real{0}))) continue;
            const Real wa = W.row(i).dot(e.A.col(i));
            if (wa > Real{1e-9} * wr[i] && wa / W(i, i) * T > Real{1e-6})
                return {label(i), std::format(
                    "the state of {} alone grows at {:.6g} /s (its own conductance reads {:.6g} "
                    "where it cannot be negative)", label(i), wa / W(i, i), -wa)};
        }
        const auto& ex = e.exact;
        if (ex.lambda.size() != n || ex.V_re.rows() != n || ex.V_re.cols() != n
            || ex.V_im.rows() != n || ex.V_im.cols() != n) return {};
        for (Index k = 0; k < n; ++k) {
            const Real re = ex.lambda[k].real();
            if (!(re > Real{0}) || !(re * T > Real{1e-6})) continue;
            Real num = 0, den = 0, bound = 0;
            bool on_k = true;
            Index lead = 0;
            Real lead_w = Real{-1};
            for (const DenseMatrix* part : {&ex.V_re, &ex.V_im}) {
                const Vector a = part->col(k);
                if (has_k && (e.constraint_K * a).cwiseAbs().maxCoeff()
                                 > Real{1e-9} * (e.constraint_K.cwiseAbs() * a.cwiseAbs()).maxCoeff())
                    on_k = false;
                num += a.dot(W * (e.A * a));
                den += a.dot(W * a);
                bound += (W.cwiseAbs() * a.cwiseAbs()).dot(rmax) * a.cwiseAbs().sum();
                for (Index i = 0; i < n; ++i)
                    if (W(i, i) * a[i] * a[i] > lead_w) { lead_w = W(i, i) * a[i] * a[i]; lead = i; }
            }
            if (on_k && den > Real{0} && num > Real{1e-9} * bound && num / den * T > Real{1e-6})
                return {label(lead), std::format(
                    "its natural mode with eigenvalue {:.6g}{:+.6g}j /s gains energy at {:.6g} /s "
                    "(largest share: {})", re, ex.lambda[k].imag(), Real{2} * num / den, label(lead))};
        }
        return {};
    }

private:
    /// passive_mode_violation applies: structurally passive (passivity()), no controlled
    /// source, nonlinear device or control graph (whitelist: anything else is not judged).
    [[nodiscard]] bool passive_guard_() const {
        if (passive_guard_cached_ >= 0) return passive_guard_cached_ == 1;
        using K = pwl::DevicePool::StoredKind;
        bool ok = !has_continuous() && passivity().passive();
        for (Index b = 0; ok && b < graph_.num_branches(); ++b) {
            if (!pool_.is_registered(b)) continue;
            const K k = pool_.kind_of(b);
            ok = k == K::Resistor || k == K::VoltageSource || k == K::Switch || k == K::Capacitor
                 || k == K::Inductor || k == K::Diode || k == K::CurrentSource
                 || k == K::PWMVoltageSource || k == K::SineVoltageSource
                 || k == K::PulseVoltageSource || k == K::IdealTransformer
                 || sources::is_current_waveform(k);
        }
        passive_guard_cached_ = ok ? 1 : 0;
        return ok;
    }

    void ensure_exact_built_impl_(LTIEntry& entry) const {
        entry.exact_built = true;
        if (!has_dynamic_sources_) {
            entry.exact_b = entry.b_constant;
            if (route_by_cost_(entry)) return;   // D13: the action, or the hand-over
            entry.exact = make_exact_lti(entry.A, entry.exact_b,
                                         energy_scale_(entry, 0), h_max_, horizon_);
            ++n_eig_;
        } else if (!b_extra_fn_) {
            // sine pairs augmented (voltage or current); PWM / pulse /
            // table sources enter each step as level + ramp through
            // pwl_cols (D14)
            if (has_sine_sources_) {
                build_augmented_exact_(entry);
            } else {
                entry.exact_b = entry.b_constant;
                entry.exact = make_exact_lti(entry.A, entry.exact_b,
                                             energy_scale_(entry, 0), h_max_, horizon_);
            }
            ++n_eig_;
            const auto m = static_cast<Index>(pwl_sources_.size());
            entry.pwl_cols = DenseMatrix::Zero(entry.A.rows(), m);
            for (Index j = 0; j < m; ++j) {
                const auto& ps = pwl_sources_[static_cast<Size>(j)];
                if (ps.kind == PwlSource::PwmV || ps.kind == PwlSource::PulseV) {
                    entry.pwl_cols.col(j) = -entry.b_projection.col(ps.src_var);
                } else {
                    entry.pwl_cols.col(j) = entry.b_projection * current_stamp_(ps.branch);
                }
            }
        } else {
            entry.exact.reason =
                "b_extra_fn: a user source function has no closed form";
        }
        // a user b_extra_fn: b(t) has no closed form — the numeric
        // path owns it.
    }

    /// add-exact-propagator-strategy 15.2 (D13): the route of a DC-driven mode at its first
    /// visit, from the steps expected in it (horizon / h_max: shortcut, not re-evaluated per
    /// visit; upgrade when a mode's visits are counted). True when the dense build is not
    /// taken: tier 4 (the action, no eigenbasis) or no exact step (reason 'cost'). Modes below
    /// route_min_n_ states are dense without a look (12.2's crossover; the default circuits).
    /// shortcut: sine and piecewise-linear sources stay dense (their augmented / affine forms
    /// are not wired to the action); upgrade with a large sine-driven circuit.
    bool route_by_cost_(LTIEntry& entry) const {
        const auto n = entry.A.rows();
        if (entry.has_cont_time_ramp || n < route_min_n_) return false;
        ExpmAction act{augment_affine(entry.A.sparseView(), entry.exact_b)};
        const Real h = h_max_;
        const Real N = horizon_ > Real{0} && h > Real{0} ? std::max(Real{1}, horizon_ / h) : Real{1};
        entry.route = choose_exact_route(static_cast<Real>(n + 1), static_cast<Real>(act.A.nonZeros()),
                                         act.norm1 * h, N, route_costs_);
        if (entry.route.kernel == "dense") return false;
        if (entry.route.kernel == "implicit" && refuse_implicit_) {
            // no run that stepped exactly before is refused for cost: dense, the reason kept
            entry.route.kernel = "dense";
            entry.route.reason = "cost (dense kept: implicit segments not allowed)";
            return false;
        }
        entry.exact = ExactLTI{};
        entry.exact.norm_A1 = act.norm1;
        if (entry.route.kernel == "action") {
            entry.exact.valid = true;
            entry.exact.tier = 4;
            entry.exact.action.emplace(std::move(act));
            // the spectrum only (no eigenvectors, ~10 n^3 against the dense setup's ~1200 n^3):
            // the scan step, the settle at a diode decision and the fast samples read it
            if (n > 0) entry.exact.lambda = Eigen::EigenSolver<DenseMatrix>(entry.A, false).eigenvalues();
            return true;
        }
        entry.exact.reason = "cost: the dense setup is not repaid over " + detail::fmt_e(N)
            + " steps and the action needs " + std::to_string(entry.route.matvecs)
            + " matvecs per step (m_max " + std::to_string(route_costs_.m_max) + ")";
        return true;
    }

    /// Whether a sine voltage or current source exists (its oscillator
    /// pair is augmented into every mode's exact stepper).
    [[nodiscard]] bool detect_sine_() const {
        using K = pwl::DevicePool::StoredKind;
        for (Index b_id = 0; b_id < graph_.num_branches(); ++b_id) {
            try {
                const K k = pool_.kind_of(b_id);
                if (k == K::SineVoltageSource || k == K::SineCurrentSource) return true;
            } catch (const std::out_of_range&) {
            }
        }
        return false;
    }

    /// b_extra of a current source per ampere (compute_current_waveform_b_extra:
    /// the current leaves `from` and returns at `to`).
    [[nodiscard]] Vector current_stamp_(Index b_id) const {
        Vector st = Vector::Zero(static_cast<Index>(pool_.state_size(graph_)));
        const auto& br = graph_.branch(b_id);
        if (br.from >= 0) st[br.from] -= Real{1};
        if (br.to >= 0) st[br.to] += Real{1};
        return st;
    }

    /// The sine sources in b_extra (MNA) terms, mask-independent: per
    /// distinct ω the stamps times amp·cos φ (sin column) and amp·sin φ (cos
    /// column), and every v_dc (build_augmented_exact_'s folding).
    struct SineInputs {
        std::vector<Real> omegas;
        DenseMatrix g_sin, g_cos;   // n_mna × k
        Vector dc;                  // n_mna
    };
    [[nodiscard]] const SineInputs& sine_inputs_() const {
        if (sine_inputs_built_) return sine_inputs_cache_;
        using K = pwl::DevicePool::StoredKind;
        auto& si = sine_inputs_cache_;
        const auto n_mna = static_cast<Index>(pool_.state_size(graph_));
        si.dc = Vector::Zero(n_mna);
        std::vector<Vector> gs, gc;
        const auto add = [&](const Vector& stamp, Real f, Real amp, Real ph, Real dc) {
            si.dc += stamp * dc;
            if (f <= Real{0}) return;
            const Real w = Real{2} * std::numbers::pi_v<Real> * f;
            Size j = 0;
            while (j < si.omegas.size() && si.omegas[j] != w) ++j;
            if (j == si.omegas.size()) {
                si.omegas.push_back(w);
                gs.push_back(Vector::Zero(n_mna));
                gc.push_back(Vector::Zero(n_mna));
            }
            gs[j] += stamp * (amp * std::cos(ph));
            gc[j] += stamp * (amp * std::sin(ph));
        };
        for (Index b_id = 0; b_id < graph_.num_branches(); ++b_id) {
            if (graph_.branch(b_id).kind != topology::BranchKind::Source
                || !pool_.is_registered(b_id) || pool_.kind_of(b_id) != K::SineVoltageSource) {
                continue;
            }
            const auto& p = pool_.sine_voltage_source_params(b_id);
            Vector st = Vector::Zero(n_mna);
            st[pool_.branch_var_id_for_source(b_id, graph_)] = Real{-1};
            add(st, p.frequency, p.v_amplitude, p.phase, p.v_dc);
        }
        for (Index b_id = 0; b_id < graph_.num_branches(); ++b_id) {
            if (!pool_.is_registered(b_id) || pool_.kind_of(b_id) != K::SineCurrentSource) continue;
            const auto& p = pool_.sine_current_source_params(b_id).w;
            add(current_stamp_(b_id), p.frequency, p.v_amplitude, p.phase, p.v_dc);
        }
        const auto k = static_cast<Index>(si.omegas.size());
        si.g_sin = DenseMatrix::Zero(n_mna, k);
        si.g_cos = DenseMatrix::Zero(n_mna, k);
        for (Index j = 0; j < k; ++j) {
            si.g_sin.col(j) = gs[static_cast<Size>(j)];
            si.g_cos.col(j) = gc[static_cast<Size>(j)];
        }
        sine_inputs_built_ = true;
        return si;
    }
    mutable SineInputs sine_inputs_cache_;
    mutable bool sine_inputs_built_ = false;

    /// A piecewise-linear source: PWM (levels), pulse (levels and
    /// ramps) voltage source by its MNA source row; pulse or table
    /// current source by its stamp (current_stamp_).
    struct PwlSource {
        enum Kind { PwmV, PulseV, PulseI, TableI };
        Index branch;
        Index src_var;
        Kind kind;
    };

    /// b_extra of a piecewise-linear source per unit of its value (the
    /// stamp behind pwl_cols).
    [[nodiscard]] Vector pwl_stamp_(const PwlSource& ps) const {
        if (ps.kind == PwlSource::PwmV || ps.kind == PwlSource::PulseV) {
            Vector st = Vector::Zero(static_cast<Index>(pool_.state_size(graph_)));
            st[ps.src_var] = Real{-1};
            return st;
        }
        return current_stamp_(ps.branch);
    }

    void collect_pwl_sources_() {
        using K = pwl::DevicePool::StoredKind;
        for (Index b_id = 0; b_id < graph_.num_branches(); ++b_id) {
            const auto& branch = graph_.branch(b_id);
            if (branch.kind != topology::BranchKind::Source
                || !pool_.is_registered(b_id)) {
                continue;
            }
            const K kind = pool_.kind_of(b_id);
            if (kind == K::PWMVoltageSource || kind == K::PulseVoltageSource) {
                pwl_sources_.push_back({b_id, pool_.branch_var_id_for_source(b_id, graph_),
                                        kind == K::PulseVoltageSource ? PwlSource::PulseV
                                                                      : PwlSource::PwmV});
            }
        }
        for (Index b_id = 0; b_id < graph_.num_branches(); ++b_id) {
            if (!pool_.is_registered(b_id)) continue;
            const K kind = pool_.kind_of(b_id);
            if (kind == K::PulseCurrentSource || kind == K::PwlCurrentSource) {
                pwl_sources_.push_back({b_id, kInvalidIndex,
                                        kind == K::PulseCurrentSource ? PwlSource::PulseI
                                                                      : PwlSource::TableI});
            }
        }
    }

    /// (value, right slope) of one PWL source at t, as the overlay
    /// (compute_pwm_b_extra / compute_pulse_b_extra) evaluates it.
    [[nodiscard]] std::pair<Real, Real> pwl_value_slope_(const PwlSource& ps, Real t) const {
        switch (ps.kind) {
        case PwlSource::PulseV: {
            const auto& p = pool_.pulse_voltage_source_params(ps.branch);
            return {models::PulseVoltageSource::value_at(p, t),
                    models::PulseVoltageSource::slope_at(p, t)};
        }
        case PwlSource::PulseI: {
            const auto& p = pool_.pulse_current_source_params(ps.branch).w;
            return {models::PulseVoltageSource::value_at(p, t),
                    models::PulseVoltageSource::slope_at(p, t)};
        }
        case PwlSource::TableI: {
            // the piece the step from t lies in: the one holding the
            // midpoint to the next knot (a knot landed on exactly reads
            // its new piece however fmod rounded the wrap)
            const auto& w = pool_.pwl_current_source_params(ps.branch).w;
            const Real tn = w.next_breakpoint_after(t);
            const Real v = w.value_at(t);
            if (!std::isfinite(tn)) return {v, Real{0}};
            const Real u = w.local_time(t + Real{0.5} * (tn - t));
            if (u <= w.t.front() || u >= w.t.back()) return {v, Real{0}};
            const auto it = std::upper_bound(w.t.begin(), w.t.end(), u);
            const auto k = static_cast<std::size_t>(it - w.t.begin());
            return {v, (w.v[k] - w.v[k - 1]) / (w.t[k] - w.t[k - 1])};
        }
        case PwlSource::PwmV:
        default:
            return {models::PWMVoltageSource::value_at(
                        pool_.pwm_voltage_source_params(ps.branch), t), Real{0}};
        }
    }

    /// Build the augmented exact stepper for a sine-driven mode.
    ///
    ///   y = [x; u₁; …; u_k],  u_j = (sin ω_j t, cos ω_j t)
    ///   ẏ = [[A, Q],[0, blkdiag(S_j)]]·y + [b̃₀; 0]
    ///
    /// where Q folds every source's amplitude AND phase into the
    /// (sin, cos) pair of its frequency:
    ///   amp·sin(ωt+φ) = amp·cosφ·sin(ωt) + amp·sinφ·cos(ωt),
    /// and b̃₀ carries the reduced DC part (b_constant plus each
    /// sine source's v_dc through its −1 branch-row stamp, matching
    /// compute_sine_b_extra's sign convention exactly).
    void build_augmented_exact_(LTIEntry& entry) const {
        using K = pwl::DevicePool::StoredKind;
        struct SineInfo {
            Index src_var;          // a voltage source's row, or kInvalidIndex
            Index branch;           // a current source's branch (its stamp)
            Real omega, amp, phase, v_dc;
        };
        std::vector<SineInfo> sines;
        for (Index b_id = 0; b_id < graph_.num_branches(); ++b_id) {
            const auto& branch = graph_.branch(b_id);
            if (branch.kind != topology::BranchKind::Source ||
                !pool_.is_registered(b_id)) {
                continue;
            }
            if (pool_.kind_of(b_id) != K::SineVoltageSource) {
                continue;
            }
            const auto& p = pool_.sine_voltage_source_params(b_id);
            if (p.frequency <= Real{0}) {
                continue;    // value_at degenerates to v_dc: DC-only
            }
            sines.push_back({
                pool_.branch_var_id_for_source(b_id, graph_), kInvalidIndex,
                Real{2} * std::numbers::pi_v<Real> * p.frequency,
                p.v_amplitude, p.phase, p.v_dc});
        }
        // sine CURRENT sources: the same oscillator, entering by their stamp
        for (Index b_id = 0; b_id < graph_.num_branches(); ++b_id) {
            if (!pool_.is_registered(b_id)
                || pool_.kind_of(b_id) != K::SineCurrentSource) {
                continue;
            }
            const auto& p = pool_.sine_current_source_params(b_id).w;
            if (p.frequency <= Real{0}) {
                continue;
            }
            sines.push_back({kInvalidIndex, b_id,
                             Real{2} * std::numbers::pi_v<Real> * p.frequency,
                             p.v_amplitude, p.phase, p.v_dc});
        }

        const auto n = entry.A.rows();
        const auto n_mna =
            static_cast<Index>(entry.b_projection.cols());

        // DC part: v_dc of every sine source (frequency > 0 or not)
        // arrives through the same −1 stamp the overlay uses.
        Vector b_dc_mna = Vector::Zero(n_mna);
        for (Index b_id = 0; b_id < graph_.num_branches(); ++b_id) {
            const auto& branch = graph_.branch(b_id);
            if (branch.kind != topology::BranchKind::Source ||
                !pool_.is_registered(b_id)) {
                continue;
            }
            if (pool_.kind_of(b_id) != K::SineVoltageSource) {
                continue;
            }
            const auto& p = pool_.sine_voltage_source_params(b_id);
            b_dc_mna[pool_.branch_var_id_for_source(b_id, graph_)]
                += -p.v_dc;
        }
        for (Index b_id = 0; b_id < graph_.num_branches(); ++b_id) {
            if (pool_.is_registered(b_id)
                && pool_.kind_of(b_id) == K::SineCurrentSource) {
                b_dc_mna += current_stamp_(b_id)
                            * pool_.sine_current_source_params(b_id).w.v_dc;
            }
        }

        // Distinct frequencies, amplitude+phase folded per source.
        std::vector<Real> omegas;
        std::vector<Vector> q_sin, q_cos;    // reduced coupling cols
        std::vector<Vector> r_sin, r_cos;    // recovered-vector cols (recover_from_b · stamp)
        for (const auto& sn : sines) {
            Index j = kInvalidIndex;
            for (Size m = 0; m < omegas.size(); ++m) {
                if (omegas[m] == sn.omega) {
                    j = static_cast<Index>(m);
                    break;
                }
            }
            if (j == kInvalidIndex) {
                omegas.push_back(sn.omega);
                q_sin.push_back(Vector::Zero(n));
                q_cos.push_back(Vector::Zero(n));
                r_sin.push_back(Vector::Zero(n_mna));
                r_cos.push_back(Vector::Zero(n_mna));
                j = static_cast<Index>(omegas.size() - 1);
            }
            // −amp·sin(ωt+φ) on the source row, reduced through
            // b_projection.
            Vector stamp = Vector::Zero(n_mna);
            if (sn.src_var != kInvalidIndex) {
                stamp[sn.src_var] = Real{-1};
            } else {
                stamp = current_stamp_(sn.branch);
            }
            const Vector col = entry.b_projection * stamp;
            q_sin[static_cast<Size>(j)]
                += col * (sn.amp * std::cos(sn.phase));
            q_cos[static_cast<Size>(j)]
                += col * (sn.amp * std::sin(sn.phase));
            if (entry.recover_from_b.rows() == n_mna) {
                const Vector rc = entry.recover_from_b * stamp;
                r_sin[static_cast<Size>(j)] += rc * (sn.amp * std::cos(sn.phase));
                r_cos[static_cast<Size>(j)] += rc * (sn.amp * std::sin(sn.phase));
            }
        }

        const auto k = static_cast<Index>(omegas.size());
        entry.recover_osc = DenseMatrix::Zero(n_mna, 2 * k);
        for (Index j = 0; j < k; ++j) {
            entry.recover_osc.col(2 * j) = r_sin[static_cast<Size>(j)];
            entry.recover_osc.col(2 * j + 1) = r_cos[static_cast<Size>(j)];
        }
        entry.forced_z = Eigen::MatrixXcd::Zero(n, k);
        for (Index j = 0; j < k; ++j) {
            const auto js = static_cast<Size>(j);
            const Eigen::MatrixXcd M = std::complex<Real>(Real{0}, omegas[js])
                    * Eigen::MatrixXcd::Identity(n, n) - entry.A.template cast<std::complex<Real>>();
            const Eigen::VectorXcd q = q_cos[js].template cast<std::complex<Real>>()
                    - std::complex<Real>(Real{0}, Real{1}) * q_sin[js].template cast<std::complex<Real>>();
            const Eigen::VectorXcd z = M.partialPivLu().solve(q);
            if (z.allFinite()) entry.forced_z.col(j) = z;
        }
        DenseMatrix A_aug =
            DenseMatrix::Zero(n + 2 * k, n + 2 * k);
        A_aug.topLeftCorner(n, n) = entry.A;
        for (Index j = 0; j < k; ++j) {
            const Real w = omegas[static_cast<Size>(j)];
            A_aug.block(0, n + 2 * j, n, 1) =
                q_sin[static_cast<Size>(j)];
            A_aug.block(0, n + 2 * j + 1, n, 1) =
                q_cos[static_cast<Size>(j)];
            A_aug(n + 2 * j,     n + 2 * j + 1) =  w;   // ṡ =  w·c
            A_aug(n + 2 * j + 1, n + 2 * j)     = -w;   // ċ = −w·s
        }

        Vector b_aug = Vector::Zero(n + 2 * k);
        b_aug.head(n) =
            entry.b_constant + entry.b_projection * b_dc_mna;

        entry.exact = make_exact_lti(A_aug, b_aug,
                                     energy_scale_(entry, 2 * k), h_max_, horizon_);
        entry.exact_b = std::move(b_aug);
        entry.aug_omegas = std::move(omegas);
    }

public:
    /// add-complementarity-mode-selection D2 / task 3.1 — the k-port of
    /// the diode ports `ports` (anode, cathode node) in the backward-
    /// Euler companion network of step h under `mask`, from the state x
    /// held at t (read through the CURRENT mask's recovery map; only
    /// capacitor voltages and inductor currents enter). u: the port
    /// voltages of that network's solution; Z: v = u − Z·e for a current
    /// e drawn from each anode into its cathode. One factor per (mask, h)
    /// — the cache's event solver (`solve_at` at dt = 2h, since its
    /// companion is trapezoidal: G + C_coef/dt with C_coef = 2C, −2L) —
    /// and k + 1 back-substitutions.
    void diode_port_problem(const MaskT& mask, Real t, const Vector& x,
                            Real h,
                            const std::vector<std::pair<Index, Index>>& ports,
                            DenseMatrix& Z, Vector& u) const {
        ensure_current_resolved_();
        const LTIEntry& e = *current_entry_;
        Vector& xf = port_x_full_;
        xf = e.recover_from_state * x + e.recover_const;
        if (has_dynamic_sources_) {
            xf += e.recover_from_b * build_time_varying_b_extra_(t);
        }
        if (!e.gauges.empty()) refuse_gauge_port_(current_mask_);
        diode_port_problem_full(mask, t, xf, h, ports, Z, u);
    }

    /// Same, from a full-MNA vector at t⁻ (only capacitor branch voltages
    /// and inductor currents decide the answer).
    ///
    /// Solved for the increment δ = s − x(t⁻): J·δ = −(G·x + b(t + h)),
    /// u = v(x) + v(δ). The history form J·s = (C/h)·x − b puts C·v_C/h
    /// (1.6e6 A for 100 µF, 32 V, h = 2 ns) on both nodes of a capacitor;
    /// on an island held by weak ties (1 MΩ, g_off) its rounding, 2e-10 A,
    /// is 2e-4 V of common mode — more than a turn-on gap moves in h_e, so
    /// rounding chose the mode (DECISIONS #21: a bridge on a floating
    /// source, D2 never ON).
    void diode_port_problem_full(
        const MaskT& mask, Real t, const Vector& xf, Real h,
        const std::vector<std::pair<Index, Index>>& ports, DenseMatrix& Z,
        Vector& u) const {
        if (!cache_.gauge_islands(mask).empty()) refuse_gauge_port_(mask);
        auto it = port_gb_.find(mask);
        if (it == port_gb_.end()) {
            sparse::Matrix G, C;
            Vector b;
            pwl::assemble_segment_split(graph_, pool_, mask, G, C, b);
            it = port_gb_.emplace(mask, std::pair{std::move(G), std::move(b)}).first;
        }
        const Vector& b_c = it->second.second;
        const Real dt = Real{2} * h;   // J(2h) = G + C_phys/h: backward Euler at h
        // solve_at: J·δ = −(b_c + rhs), rhs = G·x(t⁻) + sources at t + h
        Vector& rhs = port_rhs_;
        rhs = it->second.first * xf;
        if (has_dynamic_sources_) {
            rhs += build_time_varying_b_extra_(t + h);
        }
        Vector& sol = port_sol_;
        port_solve_(mask, dt, rhs, sol);
        // Floating islands (DECISIONS #30): the factor rounds the island's
        // common mode to ε·(internal current)/G_tie, about tol_w on a bridge
        // with every diode OFF, so rounding picked modes. Each island's KCL
        // sum (boundary conductances only) is imposed exactly.
        // Shared with pwl (events/islands.hpp): the joint correction behind a
        // weak tie, a failed joint factor falls back to the sequential one.
        const auto& islands = port_islands_of_(mask);
        events::IslandCorrection corr;
        corr.prepare(islands, [&](Index ref, Vector& w) {
            rhs = -b_c;
            rhs[ref] -= Real{1};          // J·w = e_ref
            port_solve_(mask, dt, rhs, w);
        });
        // J·δ = −(G·x + b): summed over an island, g·(x + δ) = 0 (no source
        // sits on an island's boundary, internal ones cancel)
        corr.fix(islands, sol, [](const events::Island&) { return Real{0}; }, &xf);
        const auto k = static_cast<Eigen::Index>(ports.size());
        auto vp = [&](const Vector& s, std::size_t j) {
            const auto [a, c] = ports[j];
            return (a >= 0 ? s[a] : Real{0}) - (c >= 0 ? s[c] : Real{0});
        };
        u.resize(k);
        Z.resize(k, k);
        for (Eigen::Index j = 0; j < k; ++j) {
            const auto ju = static_cast<std::size_t>(j);
            u[j] = vp(xf, ju) + vp(sol, ju);
        }
        for (Eigen::Index j = 0; j < k; ++j) {
            // J·s = −(b_c + b_extra) with b_extra = E_j − b_c: J·s = −E_j
            rhs = -b_c;
            const auto [a, c] = ports[static_cast<std::size_t>(j)];
            if (a >= 0) rhs[a] += Real{1};
            if (c >= 0) rhs[c] -= Real{1};
            port_solve_(mask, dt, rhs, sol);
            corr.fix(islands, sol, [&](const events::Island& isl) {   // Σ_S(−E_j)
                return events::island_unit_sum(isl, a, c);
            });
            for (Eigen::Index i = 0; i < k; ++i)
                Z(i, j) = -vp(sol, static_cast<std::size_t>(i));
        }
        ++n_port_solves_;
    }

    /// Circuit scales of the LCP tolerances (design D4, prototype
    /// `_lcp_at`): vscale = largest source / drop / node-voltage
    /// magnitude (1 V floor), iscale = largest current-source, branch
    /// current (inductors, sources) or vscale·G of a resistor, G capped at
    /// the largest ON conductance of a diode or switch, c_max = largest
    /// capacitance. State read under the CURRENT mask.
    /// Out of line: inlined into its scheduler callers it cost bridge3 +3.3 %
    /// instructions per step (LTO; measured by variant packages).
    [[nodiscard]] PULSIM_STEP_DRIVER events::CircuitScale port_scale(Real t,
                                                  const Vector& x) const {
        ensure_current_resolved_();
        const LTIEntry& e = *current_entry_;
        scale_xf_.resize(e.recover_from_state.rows());   // reused: no heap block per event
        recover_sums_(e, t, x, scale_xf_);
        return port_scale_full(scale_xf_);
    }

    /// The scale of the state alone — its capacitor voltages and inductor
    /// currents, with the sources, drops and conductances — not of the node
    /// voltages a mask's recovery map makes of it. The start's decision reads
    /// x under a GUESSED diode mode (F-S-4): an inductor's 24 A pushed through
    /// the guessed OFF bridge's g_off read as 1.2e10 V, the LCP's tie band
    /// grew to 1.2e4 A and its four 12 A conducting ports were decided OFF.
    [[nodiscard]] events::CircuitScale port_scale_state(const Vector& x) const {
        ensure_current_resolved_();
        const LTIEntry& e = *current_entry_;
        Real vs = Real{1}, is = Real{1e-12};
        for (Index i = 0; i < x.size() && static_cast<Size>(i) < e.state_is_cap.size(); ++i) {
            if (e.state_is_cap[static_cast<Size>(i)]) vs = std::max(vs, std::abs(x[i]));
            else is = std::max(is, std::abs(x[i]));
        }
        return port_scale_full(Vector{}, vs, is);
    }

    /// Same, from a full-MNA vector (`vs0`, `is0`: floors of the two scales).
    [[nodiscard]] events::CircuitScale port_scale_full(const Vector& xf, Real vs0 = Real{1},
                                                       Real is0 = Real{1e-12}) const {
        const Index nn = graph_.num_nodes();
        events::CircuitScale sc;
        Real vs = vs0, is = is0, gmax = Real{0}, gon_max = Real{0};
        for (Index i = 0; i < static_cast<Index>(xf.size()); ++i) {
            if (i < nn) vs = std::max(vs, std::abs(xf[i]));
            else is = std::max(is, std::abs(xf[i]));
        }
        // the branch part depends on the adapter's fixed parameters only (as port_gb_):
        // walked once (~10 calls per accepted step on a PSFB); an in-place edit needs a new adapter.
        if (!branch_scale_) branch_scale_ = branch_scale_walk_();
        const BranchScale_& f = *branch_scale_;
        vs = std::max(vs, f.vs);
        is = std::max(is, f.is);
        gmax = f.gmax;
        gon_max = f.gon_max;
        sc.c_max = f.c_max;
        sc.vscale = vs;
        // A resistor stiffer than every ON switching element (a 1 µΩ ground
        // link) does not set the current scale: vs·G = 4.8e7 A on a 48 V
        // flyback let the judge and the LCP read 7.7 mA of reverse current in
        // an ON clamp diode as rounding. The ON conductances bound what flows.
        if (gon_max > Real{0}) gmax = std::min(gmax, gon_max);
        sc.iscale = std::max(is, vs * gmax);
        return sc;
    }

    /// port_scale_full's branch part: the sources', drops' and conductances' scales.
    struct BranchScale_ { Real vs = 0, is = 0, gmax = 0, gon_max = 0, c_max = 0; };
    [[nodiscard]] PULSIM_STEP_DRIVER BranchScale_ branch_scale_walk_() const {
        BranchScale_ f;
        using K = pwl::DevicePool::StoredKind;
        for (Index b = 0; b < graph_.num_branches(); ++b) {
            K kind;
            try {
                kind = pool_.kind_of(b);
            } catch (const std::out_of_range&) {
                continue;            // a branch without pool params
            }
            switch (kind) {
            case K::VoltageSource:
                f.vs = std::max(f.vs, std::abs(pool_.voltage_source_params(b).V));
                break;
            case K::SineVoltageSource: {
                const auto& p = pool_.sine_voltage_source_params(b);
                f.vs = std::max(f.vs, std::abs(p.v_dc) + std::abs(p.v_amplitude));
                break;
            }
            case K::PWMVoltageSource: {
                const auto& p = pool_.pwm_voltage_source_params(b);
                f.vs = std::max({f.vs, std::abs(p.v_high), std::abs(p.v_low)});
                break;
            }
            case K::Diode: {
                const auto& p = pool_.diode_params(b);
                f.vs = std::max({f.vs, std::abs(p.V_f), std::abs(p.V_th)});
                // g_off is a conductance in every mode, as a resistor's: a circuit with
                // no resistor left iscale at its 1e-12 A floor while a diode had to take
                // 14 A after a jump, and the port row sank under Lemke's pivot floor
                // ("secondary ray"). shortcut: an ideal part (g_off = 0) adds nothing;
                // upgrade with c_max*vscale/dt where the step is known.
                f.gmax = std::max(f.gmax, std::abs(p.g_off));
                f.gon_max = std::max(f.gon_max, std::abs(p.g_on));
                break;
            }
            case K::Switch:
                f.gon_max = std::max(f.gon_max, std::abs(pool_.switch_g_on(b)));
                f.gmax = std::max(f.gmax, std::abs(pool_.switch_g_off(b)));   // as a diode's g_off
                break;
            case K::CurrentSource:
                f.is = std::max(f.is, std::abs(pool_.current_source_params(b).I));
                break;
            // the time-varying ones too: without them a sine current into one ideal diode
            // across 10 nF had iscale = 1e-12 A, the LCP's port row (h/C = 4e-3 Ohm) scaled
            // by vscale/iscale to 4e-15, under Lemke's pivot floor: a "secondary ray"
            case K::SineCurrentSource: {
                const auto& w = pool_.sine_current_source_params(b).w;
                f.is = std::max(f.is, std::abs(w.v_dc) + std::abs(w.v_amplitude));
                break;
            }
            case K::PulseCurrentSource: {
                const auto& w = pool_.pulse_current_source_params(b).w;
                f.is = std::max({f.is, std::abs(w.v_initial), std::abs(w.v_pulsed)});
                break;
            }
            case K::PwlCurrentSource:
                for (const Real v : pool_.pwl_current_source_params(b).w.v) f.is = std::max(f.is, std::abs(v));
                break;
            case K::Resistor:
                f.gmax = std::max(f.gmax, std::abs(pool_.resistor_params(b).G));
                break;
            // a VCCS's / gyrator's current as a resistor's (vscale·g): a diode fed by one
            // alone left iscale at its 1e-12 A floor (a CCCS copies a current no
            // parameter bounds, so it is not counted)
            case K::VCCS:
                f.gmax = std::max(f.gmax, std::abs(pool_.vccs_params(b).gm));
                break;
            case K::Gyrator:
                f.gmax = std::max(f.gmax, std::abs(pool_.gyrator_params(b).g));
                break;
            case K::Capacitor:
                f.c_max = std::max(f.c_max, pool_.capacitor_params(b).C);
                break;
            default:
                break;
            }
        }
        return f;
    }

    /// add-complementarity-mode-selection D3 / task 5.1: structural
    /// passivity at the diode ports. Non-passive (the first found is
    /// named): a VCVS (gain); a resistor, capacitor or inductor with a
    /// negative value; a group of coupled inductors whose inductance
    /// matrix is not positive semidefinite (pairwise |k| <= 1 does not
    /// make three or more windings PSD). Passive but not reciprocal: an
    /// ideal transformer (named in `nonreciprocal_*`).
    [[nodiscard]] events::PassivityClass passivity() const {
        using K = pwl::DevicePool::StoredKind;
        events::PassivityClass out;
        for (Index b = 0; b < graph_.num_branches(); ++b) {
            if (!pool_.is_registered(b)) continue;
            const K kind = pool_.kind_of(b);
            const bool neg =
                (kind == K::Resistor && pool_.resistor_params(b).G < Real{0})
                || (kind == K::Capacitor && pool_.capacitor_params(b).C < Real{0})
                || (kind == K::Inductor && pool_.inductor_params(b).L < Real{0});
            if (kind == K::VCVS || neg)
                return {std::string(graph_.branch_name(b)),
                        std::string(pwl::stored_kind_name(kind)), {}, {}};
            if (kind == K::IdealTransformer && out.nonreciprocal_device.empty()) {
                out.nonreciprocal_device = std::string(graph_.branch_name(b));
                out.nonreciprocal_kind = std::string(pwl::stored_kind_name(kind));
            }
        }
        if (auto bad = coupled_inductors_not_psd_(); !bad.empty()) {
            out.device = std::move(bad);
            out.kind = "InductorCoupling";
        }
        return out;
    }

    /// The coupled-inductor groups (connected by couplings) whose
    /// inductance matrix L (L_ii self, L_ij = k·sqrt(L_i·L_j)) has an
    /// eigenvalue below −1e-12·max L_ii: the windings of the first such
    /// group, joined by '+'; empty when every group is PSD.
    [[nodiscard]] std::string coupled_inductors_not_psd_() const {
        const auto& cps = pool_.transformer_couplings();
        if (cps.empty()) return {};
        std::vector<Index> ids;
        const auto idx = [&](Index b) {
            for (std::size_t i = 0; i < ids.size(); ++i)
                if (ids[i] == b) return i;
            ids.push_back(b);
            return ids.size() - 1;
        };
        std::vector<std::pair<std::size_t, std::size_t>> edges;
        for (const auto& c : cps) {
            // two statements: argument order is unspecified (GCC numbered the
            // secondary first and named the group "L2+L1")
            const auto a = idx(c.primary_branch_id);
            const auto b = idx(c.secondary_branch_id);
            edges.emplace_back(a, b);
        }
        // union-find over the windings
        std::vector<std::size_t> root(ids.size());
        for (std::size_t i = 0; i < root.size(); ++i) root[i] = i;
        const auto find = [&](std::size_t i) {
            while (root[i] != i) i = root[i] = root[root[i]];
            return i;
        };
        for (const auto& [a, b] : edges) root[find(a)] = find(b);
        for (std::size_t g = 0; g < ids.size(); ++g) {
            if (find(g) != g) continue;
            std::vector<std::size_t> mem;
            for (std::size_t i = 0; i < ids.size(); ++i)
                if (find(i) == g) mem.push_back(i);
            const auto n = static_cast<Index>(mem.size());
            DenseMatrix L = DenseMatrix::Zero(n, n);
            const auto pos = [&](std::size_t i) {
                for (Index r = 0; r < n; ++r)
                    if (mem[static_cast<std::size_t>(r)] == i) return r;
                return Index{-1};
            };
            for (std::size_t e = 0; e < cps.size(); ++e) {
                const Index r = pos(edges[e].first), c = pos(edges[e].second);
                if (r < 0) continue;
                const auto& p = cps[e].params;
                L(r, r) = p.L_p;
                L(c, c) = p.L_s;
                // couplings on one pair add, as the assembly stamps them (assemble.hpp)
                L(r, c) += models::TwoWindingTransformer::mutual_inductance(p);
                L(c, r) = L(r, c);
            }
            const Real lmax = L.diagonal().cwiseAbs().maxCoeff();
            Eigen::SelfAdjointEigenSolver<DenseMatrix> es(L, Eigen::EigenvaluesOnly);
            if (es.info() == Eigen::Success
                && es.eigenvalues().minCoeff() >= -Real{1e-12} * lmax) {
                continue;
            }
            std::string names;
            for (const auto i : mem) {
                if (!names.empty()) names += "+";
                names += std::string(graph_.branch_name(ids[i]));
            }
            return names;
        }
        return {};
    }

    /// Port-model k-port builds (each k + 1 back-substitutions).
    [[nodiscard]] std::size_t n_port_problems() const noexcept {
        return n_port_solves_;
    }

private:
    mutable std::unordered_map<MaskT, std::pair<sparse::Matrix, Vector>> port_gb_;   // (G, b_c)
    mutable Vector port_x_full_, port_rhs_, port_sol_;
    mutable std::size_t n_port_solves_ = 0;
    mutable std::optional<BranchScale_> branch_scale_;   // port_scale_full, walked once

    /// The floating islands of the port companion per mask (DECISIONS #30,
    /// events/islands.hpp).
    mutable std::unordered_map<MaskT, std::vector<events::Island>> port_islands_;

    // R·x + r, then R_b·b_extra(t) evaluated on its own and added: the sums of
    // `Vector f = R·x + r; f += R_b·b` (Eigen evaluates an aliased product into a
    // temporary), into reused storage
    void recover_sums_(const LTIEntry& e, Real t, const Vector& x, Eigen::Ref<Vector> out) const {
        out.noalias() = e.recover_from_state * x;
        out += e.recover_const;
        if (has_dynamic_sources_) {
            rf_tmp_.resize(out.size());
            rf_tmp_.noalias() = e.recover_from_b * build_time_varying_b_extra_(t);
            out += rf_tmp_;
        }
        if (e.has_cont_time_ramp) {
            out.noalias() += e.cont_recover_time_slope * t;
        }
    }
    mutable Vector scale_xf_, rf_tmp_, proj_b_;

    void recover_plain_into_(const LTIEntry& e, Real t, const Vector& x,
                             Eigen::Ref<Vector> out, Real left_by) const {
        out.noalias() = e.recover_from_state * x;
        out += e.recover_const;
        if (has_dynamic_sources_) {
            out.noalias() += e.recover_from_b *
                             build_time_varying_b_extra_(t, left_by);
        }
        if (e.has_cont_time_ramp) {
            out.noalias() += e.cont_recover_time_slope * t;
        }
    }

    // unresolved, or a mode with a gauge island: resolve, recover, centre
    PULSIM_STEP_DRIVER void recover_full_into_slow_(Real t, const Vector& x,
                                                    Eigen::Ref<Vector> out, Real left_by) const {
        ensure_current_resolved_();
        recover_plain_into_(*current_entry_, t, x, out, left_by);
        if (!current_entry_->gauges.empty()) gauge_centre_(*current_entry_, out);
    }

    // out of line: a circuit without an island keeps node_pair_voltage's own body
    PULSIM_STEP_DRIVER Real gauge_pair_voltage_(Index from, Index to, Real t, const Vector& x,
                                                Real left_by) const {
        Vector full(current_entry_->recover_from_state.rows());
        recover_full_into(t, x, full, left_by);
        return (from >= 0 ? full[from] : Real{0}) - (to >= 0 ? full[to] : Real{0});
    }

    template <class V>
    PULSIM_STEP_DRIVER void gauge_centre_(const LTIEntry& e, V& xf) const {
        for (const auto& g : e.gauges) {
            const Real d = pwl::gauge_centre_shift(g, xf);
            for (const Index v : g.nodes) xf[v] += d;
        }
    }

    // shortcut: the LCP's port problem in a gauge mode needs the island's KCL on
    // the port currents (their sum into the island is 0); not built, refused by name.
    [[noreturn]] void refuse_gauge_port_(const MaskT& mask) const {
        throw UnsupportedError(
            "dsed", "floating_node", "", "Diode",
            "engine 'dsed': mode " + mask.to_string() + " has a gauge island (nodes with no "
            "path to ground behind OFF ideal diodes) and the diode law is posed as an LCP on it "
            "(mode_selection='lcp' / 'shadow', or a settle that hands its decision to the LCP, "
            "e.g. a candidate mode refused as a capacitor loop through a source): the port "
            "problem of a gauge mode is not built. Give the diodes R_on > 0 or one g_off > 0.");
    }

    /// `solve_at` of the port problem. Its factor numerically singular on a
    /// floating island is the bound of DECISIONS #27 exceeded (the
    /// cancellation on the island's pivot is above the tie tolerance): the
    /// typed refusal, naming the island node the factor's diagnosis names
    /// (else the first island's reference node). Any other failure passes.
    void port_solve_(const MaskT& mask, Real dt, const Vector& rhs, Vector& out) const {
        try {
            cache_.solve_at(mask, dt, rhs, out);
        } catch (const std::runtime_error& e) {
            refuse_on_island_(mask, e.what(), "the diode port problem's factor");
            throw;
        }
    }

    /// A factor or reduction "numerically singular" on a mask with a floating
    /// island: the typed refusal (DECISIONS #27), naming the island node the
    /// message names (else the first island's reference node). Else returns.
    void refuse_on_island_(const MaskT& mask, const std::string& msg, const char* what) const {
        {
            const auto& islands = port_islands_of_(mask);
            if (islands.empty() || msg.find("numerically singular") == std::string::npos) return;
            std::string node;
            for (const auto& isl : islands) {
                for (Size i = 0; i < isl.in.size(); ++i) {
                    if (!isl.in[i]) continue;
                    const std::string& nm = graph_.node(static_cast<Index>(i)).name;
                    if (nm.empty()) continue;
                    // whole name only: island node "n" must not match "node n1"
                    const auto at = msg.find("node " + nm);
                    const auto end = at + 5 + nm.size();
                    if (at != std::string::npos
                        && (end == msg.size() || !(std::isalnum(static_cast<unsigned char>(msg[end]))
                                                   || msg[end] == '_')))
                        node = nm;
                }
            }
            if (node.empty()) node = graph_.node(islands.front().ref).name;
            throw UnsupportedError(
                "dsed", "floating_island", node, "Node",
                std::string("dsed: ") + what + " is numerically singular on the "
                "floating island at node " + node + ": its tie to ground is too weak for "
                "the cancellation on the island's pivot to stay under the selector's tie "
                "tolerance (add-complementarity-mode-selection DECISIONS #27). Tie the "
                "island to ground with a smaller resistance, or use engine='pwl' or "
                "'trbdf2'. Factor: " + msg);
        }
    }

    /// The islands of `mask` (empty when the circuit has a device the
    /// shared rule does not classify, or none floats). Resistors at or below
    /// 1 µS are ties (1 MΩ, the builder's 1 GΩ); pwl's rule is 1e-3 S.
    const std::vector<events::Island>& port_islands_of_(const MaskT& mask) const {
        auto it = port_islands_.find(mask);
        if (it != port_islands_.end()) return it->second;
        constexpr Real kWeakResistor = Real{1e-6};
        // a user b_extra_fn can inject a net current into an island: its KCL
        // sum would need that source term (reviewer finding), so no islands
        return port_islands_.emplace(mask, b_extra_fn_
            ? std::vector<events::Island>{}
            : events::find_islands(graph_, pool_, mask, kWeakResistor)).first->second;
    }

    /// Sum sine + PWM + pulse + user-supplied contributions at time t.
    /// Always returns a full-MNA-size vector even when no dynamic
    /// sources are present (the caller decides whether to short-
    /// circuit via `has_dynamic_sources_`).
    /// `left_by` > 0: a source that jumps exactly at t reads its LEFT
    /// limit, value_at(t − left_by) (a stored event sample is the left
    /// limit of the step that ended there).
    /// Memoised on (t, left_by): the locator and the judges read it once per
    /// diode at the same instant (boost_pfc: 443022 predicate evaluations,
    /// each walking the device pool). A user b_extra_fn is never memoised.
    /// The reference is to a memo buffer (two of them, the older one reused): copy it
    /// before a second call (f(t1) − f(t2) through two references can read 0).
    [[nodiscard]] const Vector& build_time_varying_b_extra_(Real t, Real left_by = Real{0}) const {
        // two slots (a step's start and its end are read in turn by every diode predicate
        // and by the bound's ceiling: one slot rebuilt the vector at each change of time)
        for (int k = 0; k < 2; ++k)
            if (bx_valid_[k] && t == bx_t_[k] && left_by == bx_left_[k]) {
                bx_last_ = k;
                return bx_buf_[k];
            }
        const int slot = 1 - bx_last_;   // the older one
        Vector& b = bx_buf_[slot];
        // both buffers are sized by the first build: the other one's first use must not
        // allocate (rhs_into's zero-allocation contract, test_zero_alloc)
        if (const auto nb = static_cast<Index>(pool_.state_size(graph_)); bx_buf_[1 - slot].size() != nb) {
            bx_buf_[1 - slot].setZero(nb);
            bx_valid_[1 - slot] = false;
        }
        // step::SourceAccumulator (refactor-unified-transient-stepper
        // group 1): the per-kind dense passes' sums bit for bit on a zeroed
        // buffer (DECISIONS 21); b_extra_fn last, as before.
        b.setZero(static_cast<Index>(pool_.state_size(graph_)));
        src_acc_.add(pool_, graph_, b, t, left_by);
        if (b_extra_fn_) {
            b += b_extra_fn_(t);
        }
        bx_t_[slot] = t;
        bx_left_[slot] = left_by;
        bx_valid_[slot] = !b_extra_fn_;
        bx_absmax_[slot] = b.size() ? b.cwiseAbs().maxCoeff() : Real{0};
        bx_last_ = slot;
        return b;
    }
    mutable Vector bx_buf_[2];
    mutable Real bx_t_[2] = {Real{0}, Real{0}}, bx_left_[2] = {Real{0}, Real{0}};
    mutable Real bx_absmax_[2] = {Real{0}, Real{0}};
    mutable bool bx_valid_[2] = {false, false};
    mutable int bx_last_ = 0;

    void invalidate_continuous_() const noexcept {
        current_entry_ = nullptr;
        plain_entry_ = nullptr;
    }

    void augment_entry_with_continuous_(LTIEntry& entry) const {
        const auto& csg = *cont_rt_.sg;
        const auto aff = csg.extract_affine(
            cont_chain_->signals(), Real{0}, cont_rt_.regions, cont_rt_.cmp_states);
        const Index n_s = entry.A.rows();
        const Index n_c = static_cast<Index>(csg.n_states());
        const Index n_y = static_cast<Index>(csg.n_probes());
        const Index n_u = static_cast<Index>(csg.n_outputs());
        const Index n_mna = entry.recover_from_state.rows();

        DenseMatrix B_u = DenseMatrix::Zero(n_mna, n_u);
        for (const auto& s : csg.sinks) {
            if (s.mna_row >= 0 && s.mna_row < n_mna && s.out_idx >= 0 && s.out_idx < n_u) {
                B_u(s.mna_row, s.out_idx) += s.gain;
            }
        }
        DenseMatrix E_y = DenseMatrix::Zero(n_y, n_mna);
        for (Index j = 0; j < n_y; ++j) {
            const Index idx = csg.probes[static_cast<Size>(j)].mna_idx;
            if (idx >= 0 && idx < n_mna) E_y(j, idx) = Real{1};
        }

        const DenseMatrix P_s = E_y * entry.recover_from_state;   // n_y x n_s
        const Vector p_0 = E_y * entry.recover_const;             // n_y
        const DenseMatrix H_yb = E_y * entry.recover_from_b;      // n_y x n_mna
        const DenseMatrix H_yu = H_yb * B_u;                      // n_y x n_u

        DenseMatrix K_s = DenseMatrix::Zero(n_u, n_s);
        DenseMatrix K_c = DenseMatrix::Zero(n_u, n_c);
        Vector k_0 = Vector::Zero(n_u);
        DenseMatrix K_b = DenseMatrix::Zero(n_u, n_mna);
        Vector k_t = Vector::Zero(n_u);
        if (n_u > 0) {
            DenseMatrix W = DenseMatrix::Identity(n_u, n_u) - aff.D_hy * H_yu;
            Eigen::PartialPivLU<DenseMatrix> lu(W);
            if (!(std::abs(lu.determinant()) > Real{1e-14})) {
                throw blockchain::ControlGraphBuildError(
                    "control graph: algebraic loop between continuous controller and circuit");
            }
            if (n_s > 0 && n_y > 0) K_s = lu.solve(aff.D_hy * P_s);
            if (n_c > 0) K_c = lu.solve(aff.C_hc);
            k_0 = lu.solve(aff.D_hy * p_0 + aff.d_h);
            if (n_y > 0) K_b = lu.solve(aff.D_hy * H_yb);
            if (csg.uses_time) k_t = lu.solve(aff.d_ht);
        }

        const DenseMatrix Bp_Bu = entry.b_projection * B_u;       // n_s x n_u
        const DenseMatrix Rb_Bu = entry.recover_from_b * B_u;     // n_mna x n_u

        const Index n_aug = n_s + n_c;
        DenseMatrix A_aug = DenseMatrix::Zero(n_aug, n_aug);
        if (n_s > 0) {
            A_aug.topLeftCorner(n_s, n_s) = entry.A;
            if (n_u > 0) A_aug.topLeftCorner(n_s, n_s) += Bp_Bu * K_s;
            if (n_c > 0 && n_u > 0) A_aug.topRightCorner(n_s, n_c) = Bp_Bu * K_c;
        }
        if (n_c > 0) {
            if (n_s > 0 && n_y > 0) {
                A_aug.bottomLeftCorner(n_c, n_s) = aff.B_cy * P_s;
                if (n_u > 0) A_aug.bottomLeftCorner(n_c, n_s) += aff.B_cy * (H_yu * K_s);
            }
            A_aug.bottomRightCorner(n_c, n_c) = aff.A_c;
            if (n_u > 0 && n_y > 0) A_aug.bottomRightCorner(n_c, n_c) += aff.B_cy * (H_yu * K_c);
        }

        Vector b_const_aug = Vector::Zero(n_aug);
        if (n_s > 0) {
            b_const_aug.head(n_s) = entry.b_constant;
            if (n_u > 0) b_const_aug.head(n_s) += Bp_Bu * k_0;
        }
        if (n_c > 0) {
            b_const_aug.tail(n_c) = aff.b_c;
            if (n_y > 0) {
                b_const_aug.tail(n_c) += aff.B_cy * p_0;
                if (n_u > 0) b_const_aug.tail(n_c) += aff.B_cy * (H_yu * k_0);
            }
        }

        DenseMatrix b_proj_aug = DenseMatrix::Zero(n_aug, n_mna);
        if (n_s > 0) {
            b_proj_aug.topRows(n_s) = entry.b_projection;
            if (n_u > 0) b_proj_aug.topRows(n_s) += Bp_Bu * K_b;
        }
        if (n_c > 0 && n_y > 0) {
            b_proj_aug.bottomRows(n_c) = aff.B_cy * H_yb;
            if (n_u > 0) b_proj_aug.bottomRows(n_c) += aff.B_cy * (H_yu * K_b);
        }

        DenseMatrix rec_s_aug = DenseMatrix::Zero(n_mna, n_aug);
        if (n_s > 0) {
            rec_s_aug.leftCols(n_s) = entry.recover_from_state;
            if (n_u > 0) rec_s_aug.leftCols(n_s) += Rb_Bu * K_s;
        }
        if (n_c > 0 && n_u > 0) rec_s_aug.rightCols(n_c) = Rb_Bu * K_c;

        Vector rec_c_aug = entry.recover_const;
        if (n_u > 0) rec_c_aug += Rb_Bu * k_0;
        DenseMatrix rec_b_aug = entry.recover_from_b;
        if (n_u > 0) rec_b_aug += Rb_Bu * K_b;

        Vector b_time_slope = Vector::Zero(n_aug);
        Vector rec_time_slope = Vector::Zero(n_mna);
        if (csg.uses_time) {
            if (n_s > 0 && n_u > 0) b_time_slope.head(n_s) = Bp_Bu * k_t;
            if (n_c > 0) {
                b_time_slope.tail(n_c) = aff.b_ct;
                if (n_y > 0 && n_u > 0) b_time_slope.tail(n_c) += aff.B_cy * (H_yu * k_t);
            }
            if (n_u > 0) rec_time_slope = Rb_Bu * k_t;
        }

        if (!aff.slide_rows.empty()) {
            const DenseMatrix Y_s = (n_y > 0 && n_aug > 0)
                ? DenseMatrix(E_y * rec_s_aug)
                : DenseMatrix(DenseMatrix::Zero(n_y, n_aug));
            const Vector Y_t = (n_y > 0)
                ? Vector(E_y * rec_time_slope)
                : Vector(Vector::Zero(n_y));
            for (const auto& sr : aff.slide_rows) {
                if (sr.xc_idx < 0 || sr.xc_idx >= n_c) continue;
                const Index row = n_s + sr.xc_idx;
                A_aug.row(row).setZero();
                b_const_aug[row] = Real{0};
                b_proj_aug.row(row).setZero();
                b_time_slope[row] = Real{0};
            }
            for (const auto& sr : aff.slide_rows) {
                if (sr.xc_idx < 0 || sr.xc_idx >= n_c) continue;
                const Index row = n_s + sr.xc_idx;
                Eigen::RowVectorXd de_dxaug = Eigen::RowVectorXd::Zero(n_aug);
                for (Index c = 0; c < n_c; ++c) {
                    de_dxaug[n_s + c] += sr.de_dxc[static_cast<Size>(c)];
                }
                Real de_dyp_Yt = Real{0};
                for (Index j = 0; j < n_y; ++j) {
                    const Real dj = sr.de_dyp[static_cast<Size>(j)];
                    if (dj != Real{0}) {
                        de_dxaug += dj * Y_s.row(j);
                        de_dyp_Yt += dj * Y_t[j];
                    }
                }
                A_aug.row(row).noalias() = -sr.kp * (de_dxaug * A_aug);
                b_const_aug[row] = -sr.kp * (de_dxaug.dot(b_const_aug) + de_dyp_Yt + sr.de_dt);
                if (n_mna > 0) {
                    b_proj_aug.row(row).noalias() = -sr.kp * (de_dxaug * b_proj_aug);
                }
                b_time_slope[row] = -sr.kp * de_dxaug.dot(b_time_slope);
            }
        }

        const bool has_t_ramp = (b_time_slope.size() > 0 && b_time_slope.cwiseAbs().maxCoeff() > Real{0})
                             || (rec_time_slope.size() > 0 && rec_time_slope.cwiseAbs().maxCoeff() > Real{0});
        entry.has_cont_time_ramp = has_t_ramp;
        if (has_t_ramp) {
            entry.cont_b_time_slope = std::move(b_time_slope);
            entry.cont_recover_time_slope = std::move(rec_time_slope);
        }

        entry.A = std::move(A_aug);
        entry.b_constant = std::move(b_const_aug);
        entry.b_projection = std::move(b_proj_aug);
        entry.recover_from_state = std::move(rec_s_aug);
        entry.recover_const = std::move(rec_c_aug);
        entry.recover_from_b = std::move(rec_b_aug);
        // the augmented map has no low parts (refine_full_into then leaves the row)
        entry.recover_from_state_lo.resize(0, 0);
        entry.recover_const_lo.resize(0);
        entry.recover_from_b_lo.resize(0, 0);

        for (Index i = 0; i < n_c; ++i) {
            const auto& st = csg.states[static_cast<Size>(i)];
            entry.state_row_indices.push_back(-1);
            entry.state_is_cap.push_back(false);
            entry.state_mass.push_back(st.scale > Real{0} ? st.scale : Real{1});
            entry.state_labels.push_back(st.name);
        }
        if (entry.constraint_K.rows() > 0 && n_c > 0) {
            DenseMatrix K_aug = DenseMatrix::Zero(entry.constraint_K.rows(), n_aug);
            K_aug.leftCols(n_s) = entry.constraint_K;
            entry.constraint_K = std::move(K_aug);
        }
        if (entry.energy_weight.rows() == n_s && entry.energy_weight.cols() == n_s && n_c > 0) {
            DenseMatrix W_aug = DenseMatrix::Identity(n_aug, n_aug);
            W_aug.topLeftCorner(n_s, n_s) = entry.energy_weight;
            entry.energy_weight = std::move(W_aug);
        }
    }

    /// Lazily resolve the per-mask LTI entry. Sets the hot pointer
    /// `current_entry_` so subsequent calls skip the map lookup.
    void ensure_current_resolved_() const {
        if (current_entry_) return;
        if (!current_mask_set_) {
            throw std::runtime_error(
                "NativeCircuitBuilderAdapter: current_mask not set");
        }
        if (has_continuous()) {
            const Size csig = cont_rt_.mode_signature();
            // the hash names the mode to the scheduler; two modes on one hash
            // would restore the wrong one, so a collision is refused
            const auto [mit, fresh] = cont_modes_by_sig_.try_emplace(
                csig, cont_rt_.regions, cont_rt_.cmp_states);
            if (!fresh && (mit->second.first != cont_rt_.regions
                           || mit->second.second != cont_rt_.cmp_states)) {
                throw std::runtime_error(
                    "exact engine: two modes of the continuous control graph share "
                    "a mode signature (hash collision); run it on engine='trbdf2'");
            }
            // the cache key holds the full mode, not its hash
            std::string ckey = current_mask_.to_string() + "#";
            for (int r : cont_rt_.regions) ckey += std::to_string(r) + ",";
            for (bool b : cont_rt_.cmp_states) ckey += b ? '1' : '0';
            auto cit = cont_mask_cache_.find(ckey);
            if (cit == cont_mask_cache_.end()) {
                auto lti = [&] {
                    try {
                        return cache_.compute_lti_state_space(current_mask_);
                    } catch (const std::runtime_error& e) {
                        refuse_on_island_(current_mask_, e.what(), "the mode's reduction");
                        if (std::string_view{e.what()}.find("numerically singular")
                            != std::string_view::npos)
                            throw UnsupportedError(
                                "dsed", "extraction", "", "",
                                std::string("dsed: ") + e.what()
                                    + " Use engine='pwl' or 'trbdf2'.");
                        throw;
                    }
                }();
                LTIEntry entry;
                entry.A = std::move(lti.A);
                entry.b_constant = std::move(lti.b_constant);
                entry.b_projection = std::move(lti.b_projection);
                entry.state_row_indices = std::move(lti.state_row_indices);
                entry.state_is_cap = std::move(lti.state_is_cap);
                entry.recover_from_state = std::move(lti.recover_from_state);
                entry.recover_const = std::move(lti.recover_const);
                entry.recover_from_b = std::move(lti.recover_from_b);
                entry.recover_from_state_lo = std::move(lti.recover_from_state_lo);
                entry.recover_const_lo = std::move(lti.recover_const_lo);
                entry.recover_from_b_lo = std::move(lti.recover_from_b_lo);
                entry.state_mass = std::move(lti.state_mass);
                entry.constraint_K = std::move(lti.constraint_K);
                entry.constraint_k = std::move(lti.constraint_k);
                entry.energy_weight = std::move(lti.energy_weight);
                entry.constraint_devices = std::move(lti.constraint_devices);
                entry.state_labels = std::move(lti.state_labels);
                entry.gauges = cache_.gauge_islands(current_mask_);
                augment_entry_with_continuous_(entry);
                auto [it2, _] = cont_mask_cache_.emplace(ckey, std::move(entry));
                current_entry_ = &it2->second;
            } else {
                current_entry_ = &cit->second;
            }
            plain_entry_ = current_entry_->gauges.empty() ? current_entry_ : nullptr;
            return;
        }
        auto it = mask_cache_.find(current_mask_);
        if (it == mask_cache_.end()) {
            auto lti = [&] {
                try {
                    return cache_.compute_lti_state_space(current_mask_);
                } catch (const std::runtime_error& e) {
                    refuse_on_island_(current_mask_, e.what(), "the mode's reduction");
                    if (std::string_view{e.what()}.find("numerically singular")
                        != std::string_view::npos)
                        throw UnsupportedError(
                            "dsed", "extraction", "", "",
                            std::string("dsed: ") + e.what()
                                + " Use engine='pwl' or 'trbdf2'.");
                    throw;
                }
            }();
            if (b_extra_fn_ && lti.constraint_K.rows() > 0) {
                // the flow keeps K·x' = 0, so a user injection on a
                // constraint row would break K·x = k unseen (no closed form)
                throw UnsupportedError(
                    "dsed", "extraction", "", "",
                    "dsed: this mode has dependent states (a capacitor loop or an "
                    "inductor cut-set) and the run has a user b_extra_fn, whose "
                    "injection on the constraint has no closed form. Add a series "
                    "resistance, or use engine='pwl' or 'trbdf2'.");
            }
            LTIEntry entry{
                std::move(lti.A),
                std::move(lti.b_constant),
                std::move(lti.b_projection),
                std::move(lti.state_row_indices),
                std::move(lti.state_is_cap),
                std::move(lti.recover_from_state),
                std::move(lti.recover_const),
                std::move(lti.recover_from_b),
            };
            entry.recover_from_state_lo = std::move(lti.recover_from_state_lo);
            entry.recover_const_lo = std::move(lti.recover_const_lo);
            entry.recover_from_b_lo = std::move(lti.recover_from_b_lo);
            entry.state_mass = std::move(lti.state_mass);
            entry.constraint_K = std::move(lti.constraint_K);
            entry.constraint_k = std::move(lti.constraint_k);
            entry.energy_weight = std::move(lti.energy_weight);
            entry.constraint_devices = std::move(lti.constraint_devices);
            entry.state_labels = std::move(lti.state_labels);
            entry.gauges = cache_.gauge_islands(current_mask_);
            if (!entry.gauges.empty()) {
                auto& names = gauge_nodes_[current_mask_.to_string()];
                for (const auto& g : entry.gauges)
                    for (const Index v : g.nodes) {
                        const auto& nm = graph_.node(v).name;
                        names.push_back(nm.empty() ? "n" + std::to_string(v) : std::string(nm));
                    }
            }
            // The exact stepper's eigendecomposition is built
            // LAZILY, on the first exact_advance_state call —
            // measured at N = 400 states it is 252 ms of the
            // 254 ms mask-resolve cost, and the Auto scheduler
            // resolves masks without ever stepping exactly.
            // (v2.0 Phase 3 item 4.)
            auto [iter, inserted] = mask_cache_.emplace(
                current_mask_, std::move(entry));
            current_entry_ = &iter->second;
        } else {
            current_entry_ = &it->second;
        }
        plain_entry_ = current_entry_->gauges.empty() ? current_entry_ : nullptr;
    }

    // -----------------------------------------------------------------

    const topology::Graph&    graph_;
    const pwl::DevicePool&    pool_;
    mutable std::map<std::string, std::vector<std::string>> gauge_nodes_;
    // after graph_ / pool_: its initializer reads them
    mutable step::SourceAccumulator src_acc_{pool_, graph_};
    pwl::PwlStateSpaceCache&  cache_;
    std::vector<ReinitRecord> reinit_log_;
    std::vector<ReinitRecord> proj_log_;   // record_event_projection's records
    bool proj_rec_open_ = false;        // record_event_projection: its last record, extendable
    std::size_t proj_rec_idx_ = 0;
    Vector proj_rec_xout_;
    Vector proj_rec_x0_;                // its first round's x0 (the event's charges)
    Real proj_rec_src_work_ = Real{0};  // the sources' work already inside the open record's dW
    std::function<Vector(Real)> b_extra_fn_;
    bool refuse_implicit_ = false;     // 13.2: refuse a tier-3 segment
    bool                       has_dynamic_sources_;
    bool                       has_sine_sources_;
    std::vector<PwlSource>     pwl_sources_;
    mutable Vector pwl_v_, pwl_s_, pwl_c0_, pwl_c1_;

    MaskT  current_mask_{};
    bool   current_mask_set_ = false;

    // mutable: A_matrix / b_vector / rhs are conceptually const but
    // need to populate the lazy per-mask cache.
    mutable std::unordered_map<MaskT, LTIEntry> mask_cache_;
    mutable std::unordered_map<std::string, LTIEntry> cont_mask_cache_;
    mutable std::unordered_map<Size, std::pair<std::vector<int>, std::vector<bool>>> cont_modes_by_sig_;
    blockchain::BlockChain* cont_chain_ = nullptr;
    mutable blockchain::ContinuousRuntimeState cont_rt_;
    mutable Vector cont_xf_;
    mutable Vector cont_xdot_tmp_, cont_xf_eps_, cont_x_eps_;
    // Phase-0 fix #5: exact-mask → dense sequential mode id intern
    // table backing mode_id(). Grows by #visited modes only.
    mutable std::unordered_map<MaskT, int> mode_ids_;
    mutable LTIEntry* current_entry_ = nullptr;
    // current_entry_ when its mode has no gauge island, else null (the hot readers'
    // one test: resolved and gauge-free)
    mutable const LTIEntry* plain_entry_ = nullptr;
    Real h_max_ = Real{1e-5};
    Real horizon_ = Real{0};
    mutable int passive_guard_cached_ = -1;   // passive_guard_(): -1 not asked yet
    mutable std::size_t n_eig_ = 0;
    mutable Real build_seconds_ = 0;
    mutable Vector aug_in_, aug_out_;
    // 10.1: the fixed-step pairs' bytes over every mask, and their budget (64 MiB)
    mutable std::size_t pg_bytes_ = 0, n_pg_builds_ = 0, n_fixed_steps_ = 0, fixed_flops_ = 0,
                        n_pg_refused_ = 0;
    std::size_t pg_budget_ = std::size_t{64} << 20;
    // 15.2 / 15.4 (D13): the route rule's constants and the size below which a mode is dense
    ExactRouteCosts route_costs_{};
    Eigen::Index route_min_n_ = 65;
public:
    // the route is decided at a mode's first build: a new rule rebuilds the modes
    void set_route_costs(const ExactRouteCosts& c) { route_costs_ = c; drop_exact_(); }
    void set_route_min_n(Eigen::Index n) { route_min_n_ = n; drop_exact_(); }
private:
    void drop_exact_() {
        for (auto& [m, e] : mask_cache_) {
            e.exact_built = false;
            e.exact = ExactLTI{};
        }
        for (auto& [k, e] : cont_mask_cache_) {
            e.exact_built = false;
            e.exact = ExactLTI{};
        }
        pg_bytes_ = 0;
    }
private:
};

}  // namespace pulsim::dsed
