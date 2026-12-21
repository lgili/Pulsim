#pragma once

// =============================================================================
// pwl/mode_ports.hpp — the diode k-port of one fixed-step decision site
// (add-complementarity-mode-selection D2, tasks 4.2 / 4b.3 / 6.3 on `pwl`).
//
// A pwl decision site (a trapezoidal step, a restart stage at γ·h on the
// factor of 2γh, a split sub-step at dt₂, the static step) solves
// J(mask, dt)·s = −(b_c + b_extra). Cutting every diode out as a port gives
// v = u − Z·e (e: current drawn from each anode into its cathode) under the
// site's starting mask.
//
//   * every pass (`site`): the site's own system, solved through the cache's
//     factor of that (mask, dt) — the very solve the settle's first round
//     makes (DECISIONS F1). The selector's 100·h / 1e4·h tie passes get the
//     same model: on pwl the next decision site is one step away
//     (DECISIONS F2).
//
// Floating islands (DECISIONS F1, the dsed adapter's DECISIONS #30 idea,
// re-implemented here): nodes joined by strong elements and tied to the rest
// only through OFF switches / diodes and resistors of ≤ 1 mS. The factor
// rounds such an island's common mode to ε·(internal current)/G_boundary
// (1e-5 V on a 1 mF bus at dt = 10 µs behind 1 MΩ). The island's KCL sum —
// every internal stamp, C/dt included, cancels — is imposed exactly after
// each solve: σ = g·s − Σ_S f, s −= w·σ/(g·w), w = J⁻¹e_ref; one more
// back-substitution per island and site. Disabled for a circuit with a
// device kind the rule does not classify.
//
// The selector's judge reads the engine's own (uncorrected) solve, so on an
// island a mode the corrected model calls consistent can fail the judge by
// the rounding of F1 (counted as `inconsistent`). A current source joins
// its terminals, so a bus fed by one to ground is not seen as an island
// (accuracy only: no correction is made, none is wrong).
//
// Branch-form diodes (add-branch-form-ideal-switch 6.1) are ports with their
// own R_on; an ideal one (R_on = 0) has no ON conductance to cut, so the
// caller poses the site with it OFF (`ideal(j)`: the selector's OFF
// coordinates) and the LCP reads its crossing signals directly: the port
// current i_s when it conducts, the gap w = V_f − v when it blocks.
// =============================================================================

#include "pulsim/events/islands.hpp"
#include "pulsim/events/mode_refusal.hpp"
#include "pulsim/events/mode_selector.hpp"
#include "pulsim/models/switched_diode.hpp"
#include "pulsim/numeric/dense.hpp"
#include "pulsim/numeric/types.hpp"
#include "pulsim/pwl/assemble.hpp"
#include "pulsim/pwl/cache.hpp"
#include "pulsim/pwl/device_pool.hpp"
#include "pulsim/pwl/diode_event_state.hpp"
#include "pulsim/stamping/branch_coord.hpp"
#include "pulsim/topology/graph.hpp"
#include "pulsim/topology/switch_state.hpp"

#include <optional>
#include <limits>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace pulsim::pwl {

class PwlModePorts {
public:
    /// Resistors at or below this conductance do not join an island (ties,
    /// bleeders, the builder's 1 GΩ regularisers): DECISIONS F1.
    static constexpr Real kWeakResistor = Real{1e-3};

    PwlModePorts(const PwlModePorts&) = delete;  // last_isl_ points into its own map
    PwlModePorts(const PwlStateSpaceCache& cache, const topology::Graph& graph,
                 const DevicePool& pool, const DiodeEventState& diodes)
        : cache_{cache}, graph_{graph}, pool_{pool} {
        for (const auto& d : diodes.entries()) {
            if (d.var >= 0 && branch_form_.empty()) {
                branch_form_ = std::string(graph.branch_name(d.branch_id));
            }
            nodes_.emplace_back(d.from, d.to);
            // a branch-form diode's own R_on (0: ideal, posed in OFF
            // coordinates by the selector, cut out of the site's mask)
            ports_.push_back(events::DiodePort{
                d.var >= 0 ? pool.branch_R_on(d.branch_id) : Real{1} / d.g_on,
                d.g_off, d.V_f, d.V_th});
        }
    }

    /// First branch-form diode (empty: every diode is a resistor pair).
    [[nodiscard]] const std::string& branch_form_diode() const noexcept {
        return branch_form_;
    }
    [[nodiscard]] const std::vector<events::DiodePort>& ports() const noexcept {
        return ports_;
    }
    /// Rebuild ports and invalidate cached site/b_const/scale state after
    /// online electrical feedback updated diode parameters in `pool_`/`diodes`.
    void refresh_after_feedback(const DiodeEventState& diodes) {
        ports_.clear();
        const auto& es = diodes.entries();
        ports_.reserve(es.size());
        for (const auto& d : es) {
            ports_.push_back(events::DiodePort{
                d.var >= 0 ? pool_.branch_R_on(d.branch_id) : Real{1} / d.g_on,
                d.g_off, d.V_f, d.V_th});
        }
        bconst_cache_.clear();
        site_cache_.clear();
        scale_fixed_.reset();
    }
    /// Port j is an ideal diode (R_on = 0): posed OFF in the site's mask.
    [[nodiscard]] bool ideal(std::size_t j) const noexcept {
        return ports_[j].R_on == Real{0};
    }

    /// F9 (task 7.1): port j, ON in `on`, is the only strong link of a node
    /// set that its release leaves joined to the rest by leaks alone (OFF
    /// diodes and switches, resistors at or below the ports' largest g_off):
    /// by KCL its current is those leaks' current and its ON state only pins
    /// that island's otherwise undetermined potential. Conductance form only
    /// (D10: an ideal port's island takes the centre of its interval).
    template <class MaskOf>
    [[nodiscard]] bool pins_island(MaskOf&& mask_of, std::vector<char> on, std::size_t j) const {
        if (ideal(j)) return false;
        Real g_leak = Real{0};
        for (const auto& p : ports_) g_leak = std::max(g_leak, p.g_off);
        auto on_island = [&](const std::vector<char>& m) {
            for (const auto& isl : events::find_islands(graph_, pool_, mask_of(m), g_leak))
                for (const Index n : {nodes_[j].first, nodes_[j].second})
                    if (n >= 0 && n < static_cast<Index>(isl.in.size()) && isl.in[n]) return true;
            return false;
        };
        if (on_island(on)) return false;
        on[j] = 0;
        return on_island(on);
    }
    [[nodiscard]] Size solves() const noexcept { return solves_; }
    /// Islands corrected so far (one per island and port problem).
    [[nodiscard]] Size island_corrections() const noexcept { return fixes_; }

    /// Pass 0: the k-port of the site's own system J(mask, dt)·s =
    /// −(b_c + b_extra) — the cache's direct solve of that (mask, dt), then
    /// each floating island's KCL imposed exactly. dt = 0: static.
    /// Z and the island correction depend on (mask, dt) only (unit
    /// right-hand sides): built once per pair and kept (branch-form DECISIONS #40), so a
    /// site costs the one solve for u — none when `x_site` is the engine's
    /// own solve of J(mask, dt)·s = −(b_c + b_extra), the same bits.
    void site(const topology::SwitchStateMask& mask, Real dt,
              const Vector& b_extra, DenseMatrix& Z, Vector& u,
              const Vector* x_site = nullptr) {
        const auto& isl = islands_(mask);
        const Vector& b_c = bconst_(mask);
        SiteEntry& e = entry_(mask, dt, isl, b_c);
        if (!e.z_ready) build_z_(e, mask, dt, isl, b_c);
        if (x_site) {
            sol_ = *x_site;
        } else {
            cache_.solve_at(mask, dt, b_extra, sol_);
            ++solves_;
        }
        // Σ_S f, f = −(b_c + b_extra): the exact sum of the given rows.
        const Size f0 = e.corr.fixes();
        e.corr.fix(isl, sol_, [&](const events::Island& s) {
            return -events::island_exact_sum(s, b_c, &b_extra);
        });
        fixes_ += e.corr.fixes() - f0;
        ports_of_(sol_, u);
        Z = e.Z;
    }
    /// `mask` holds a floating island (its KCL is imposed on every solve).
    [[nodiscard]] bool has_islands(const topology::SwitchStateMask& mask) {
        return !islands_(mask).empty();
    }
    /// Impose the islands' KCL on `s`, a solve of J(mask, dt)·s = −(b_c + b_extra),
    /// as `site` does on its u (the same correction: the same bits).
    void correct(const topology::SwitchStateMask& mask, Real dt, const Vector& b_extra,
                 Vector& s) {
        const auto& isl = islands_(mask);
        if (isl.empty()) return;
        const Vector& b_c = bconst_(mask);
        SiteEntry& e = entry_(mask, dt, isl, b_c);
        const Size f0 = e.corr.fixes();
        e.corr.fix(isl, s, [&](const events::Island& is) {
            return -events::island_exact_sum(is, b_c, &b_extra);
        });
        fixes_ += e.corr.fixes() - f0;
    }
    /// The ON current each diode's reading on `x` can carry from round-off
    /// alone (DECISIONS F11), `x` a solve of J(mask, dt)·x = −(b_c + b_extra):
    /// trbdf2's predicate_noise estimate eps·(J⁻¹·r + |x|), r = |J|·|x| +
    /// |b_c| + |b_extra|, read through the diode's two nodes (× g_on) or its
    /// branch current. Two solves on the resident factor; `res` in diode
    /// order, 0 for an OFF bit.
    void current_resolution(const DiodeEventState& diodes, const std::vector<char>& on,
                            const topology::SwitchStateMask& mask, Real dt,
                            const Vector& b_extra, const Vector& x, std::vector<Real>& res) {
        const Vector* bc = nullptr;
        const sparse::Matrix* J = cache_.resident_event_matrix(mask, dt, &bc);
        if (J == nullptr) {
            assemble_segment(graph_, pool_, mask, dt, res_J_, res_bc_);
            J = &res_J_;
            bc = &res_bc_;
        }
        res_r_ = J->cwiseAbs() * x.cwiseAbs();
        res_r_ += bc->cwiseAbs() + b_extra.cwiseAbs();
        res_rhs_ = -res_r_;
        cache_.solve_at(mask, dt, res_rhs_, res_y_);   // factor-reuse: J·y = r − b_c
        res_rhs_.setZero(x.size());
        cache_.solve_at(mask, dt, res_rhs_, res_y0_);  // factor-reuse: J·y0 = −b_c
        res_y_ -= res_y0_;
        constexpr Real eps = std::numeric_limits<Real>::epsilon();
        const auto& es = diodes.entries();
        res.assign(es.size(), Real{0});
        for (std::size_t j = 0; j < es.size(); ++j) {
            if (!on[j]) continue;
            const auto& e = es[j];
            if (e.var >= 0) {
                res[j] = eps * (std::abs(res_y_[e.var]) + std::abs(x[e.var]));
                continue;
            }
            res[j] = e.g_on * eps *
                     (std::abs(stamping::read_node_voltage(res_y_, e.from) -
                               stamping::read_node_voltage(res_y_, e.to)) +
                      std::abs(stamping::read_node_voltage(x, e.from)) +
                      std::abs(stamping::read_node_voltage(x, e.to)));
        }
    }
    /// judge_mode, an ON reading past the fixed limit judged again against
    /// `current_resolution` (the opt-in paths only: F11). Defined below.
    int judge_resolved(const DiodeEventState& diodes, const std::vector<char>& on,
                       const topology::SwitchStateMask& mask, Real dt, const Vector& b_extra,
                       const Vector& x, const events::CircuitScale& sc, Real tol);
    /// Judgements the resolution turned from a violation into a pass.
    [[nodiscard]] Size resolution_passes() const noexcept { return resolution_passes_; }
    /// Port matrices built (one per (mask, dt) seen) and reused.
    [[nodiscard]] Size port_builds() const noexcept { return port_builds_; }
    [[nodiscard]] Size port_reuses() const noexcept { return port_reuses_; }

    /// Circuit scales of the LCP tolerances (design D4), as the dsed
    /// adapter's `port_scale_full`: vscale = largest node voltage / source /
    /// drop (1 V floor); iscale = largest branch current, current source or
    /// vscale·G of a resistor; c_max = largest capacitance.
    [[nodiscard]] events::CircuitScale scale(const Vector& x) const {
        const Index nn = graph_.num_nodes();
        Real vs = Real{1}, is = Real{1e-12};
        for (Index i = 0; i < static_cast<Index>(x.size()); ++i) {
            if (i < nn) vs = std::max(vs, std::abs(x[i]));
            else is = std::max(is, std::abs(x[i]));
        }
        // the branch part depends on the run's fixed parameters only: once per run
        // (a per-site walk of every branch was the largest cost of a quiet site)
        if (!scale_fixed_) scale_fixed_ = scale_of_branches_();
        const auto& f = *scale_fixed_;
        events::CircuitScale sc;
        sc.c_max = f.c_max;
        sc.vscale = std::max(vs, f.vs);
        sc.iscale = std::max(std::max(is, f.is), sc.vscale * f.gmax);
        return sc;
    }

private:
    struct FixedScale { Real vs = 0, is = 0, gmax = 0, c_max = 0; };
    mutable std::optional<FixedScale> scale_fixed_;
    [[nodiscard]] FixedScale scale_of_branches_() const {
        FixedScale f;
        using K = DevicePool::StoredKind;
        for (Index b = 0; b < graph_.num_branches(); ++b) {
            if (!pool_.is_registered(b)) continue;
            switch (pool_.kind_of(b)) {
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
                break;
            }
            case K::Switch:
                f.gmax = std::max(f.gmax, std::abs(pool_.switch_g_off(b)));   // as a diode's g_off
                break;
            case K::CurrentSource:
                f.is = std::max(f.is, std::abs(pool_.current_source_params(b).I));
                break;
            // the time-varying ones too (as the dsed adapter's port_scale_full): without
            // them a sine current into one ideal diode across 10 nF left is at its 1e-12 A
            // floor and the port row sank under Lemke's pivot floor ("secondary ray")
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

public:

private:
    /// Per-mask memo bound: a long run on many diodes visits many masks;
    /// past this many the memo starts over (only b_c and the island lists
    /// are kept, both cheap to rebuild).
    static constexpr std::size_t kMemoMasks = 256;

    /// The (mask, dt)-only part of a site: the port matrix and the island
    /// correction (w = J⁻¹e_ref per island). A run's stamps per mask are
    /// fixed (as for b_c above: Newton devices never reach a site).
    struct SiteEntry {
        Real dt;
        DenseMatrix Z;
        events::IslandCorrection corr;
        bool z_ready = false;  // Z is built on the first `site`: `correct` needs corr only
    };

    SiteEntry& entry_(const topology::SwitchStateMask& mask, Real dt,
                      const std::vector<events::Island>& isl, const Vector& b_c) {
        auto it = site_cache_.find(mask);
        if (it != site_cache_.end()) {
            for (auto& e : it->second) {
                if (e.dt == dt) { ++port_reuses_; return e; }
            }
            // a split's sub-step dt is new at every event: keep the list short
            if (it->second.size() >= 4) it->second.erase(it->second.begin());
        } else {
            if (site_cache_.size() >= kMemoMasks) site_cache_.clear();
            it = site_cache_.emplace(mask, std::vector<SiteEntry>{}).first;
        }
        SiteEntry& e = it->second.emplace_back(SiteEntry{dt, {}, {}});
        e.corr.prepare(isl, [&](Index ref, Vector& w) {
            rhs_ = -b_c;
            rhs_[ref] -= Real{1};          // J·w = e_ref (the cache adds b_c)
            cache_.solve_at(mask, dt, rhs_, w);
        });
        solves_ += isl.size();
        return e;
    }

    /// The port matrix of an entry: one solve per port, island-corrected.
    void build_z_(SiteEntry& e, const topology::SwitchStateMask& mask, Real dt,
                  const std::vector<events::Island>& isl, const Vector& b_c) {
        const auto k = static_cast<Index>(nodes_.size());
        e.Z.resize(k, k);
        for (std::size_t j = 0; j < nodes_.size(); ++j) {
            unit_rhs_(b_c, j, rhs_);   // J·s = −E_j
            cache_.solve_at(mask, dt, rhs_, col_);
            e.corr.fix(isl, col_, [&](const events::Island& s) {
                return events::island_unit_sum(s, nodes_[j].first, nodes_[j].second);
            });
            column_(col_, j, e.Z);
        }
        solves_ += nodes_.size();
        ++port_builds_;
        e.z_ready = true;
    }

    const Vector& bconst_(const topology::SwitchStateMask& mask) {
        auto it = bconst_cache_.find(mask);
        if (it == bconst_cache_.end()) {
            if (bconst_cache_.size() >= kMemoMasks) bconst_cache_.clear();
            sparse::Matrix G, C;
            Vector b;
            assemble_segment_split(graph_, pool_, mask, G, C, b);
            it = bconst_cache_.emplace(mask, std::move(b)).first;
        }
        return it->second;
    }

    /// The islands of `mask` (events/islands.hpp, written for dsed too): empty
    /// when the circuit holds a device kind the rule does not classify.
    const std::pair<const topology::SwitchStateMask, std::vector<events::Island>>* last_isl_ =
        nullptr;
    const std::vector<events::Island>& islands_(const topology::SwitchStateMask& mask) {
        // the last mask asked: a quiet run asks the same mask every step (no hash)
        if (last_isl_ && last_isl_->first == mask) return last_isl_->second;
        auto it = islands_cache_.find(mask);
        if (it == islands_cache_.end()) {
            if (islands_cache_.size() >= kMemoMasks) islands_cache_.clear();
            it = islands_cache_
                     .emplace(mask, events::find_islands(graph_, pool_, mask, kWeakResistor))
                     .first;
        }
        last_isl_ = &*it;  // unordered_map nodes are stable until the clear above
        return it->second;
    }

    [[nodiscard]] Real vp_(const Vector& s, std::size_t j) const {
        const auto [a, c] = nodes_[j];
        return stamping::read_node_voltage(s, a) -
               stamping::read_node_voltage(s, c);
    }

    void ports_of_(const Vector& s, Vector& u) const {
        u.resize(static_cast<Index>(nodes_.size()));
        for (std::size_t j = 0; j < nodes_.size(); ++j)
            u[static_cast<Index>(j)] = vp_(s, j);
    }

    /// rhs with which solve(·) gives J·s = −E_j: −b_c + E_j (the cache adds b_c).
    void unit_rhs_(const Vector& b_c, std::size_t j, Vector& rhs) const {
        rhs = -b_c;
        const auto [a, c] = nodes_[j];
        if (stamping::node_is_active(a)) rhs[a] += Real{1};
        if (stamping::node_is_active(c)) rhs[c] -= Real{1};
    }

    void column_(const Vector& s, std::size_t j, DenseMatrix& Z) const {
        for (std::size_t i = 0; i < nodes_.size(); ++i)
            Z(static_cast<Index>(i), static_cast<Index>(j)) = -vp_(s, i);
    }

    const PwlStateSpaceCache& cache_;
    const topology::Graph& graph_;
    const DevicePool& pool_;
    std::vector<std::pair<Index, Index>> nodes_;
    std::vector<events::DiodePort> ports_;
    std::string branch_form_;
    std::unordered_map<topology::SwitchStateMask, Vector> bconst_cache_;
    std::unordered_map<topology::SwitchStateMask, std::vector<events::Island>> islands_cache_;
    std::unordered_map<topology::SwitchStateMask, std::vector<SiteEntry>> site_cache_;
    Vector rhs_, sol_, col_;
    sparse::Matrix res_J_;
    Vector res_bc_, res_r_, res_rhs_, res_y_, res_y0_;
    std::vector<Real> res_;
    Size solves_ = 0, fixes_ = 0, port_builds_ = 0, port_reuses_ = 0, resolution_passes_ = 0;
};

/// Structural passivity at the diode ports (design D3), the dsed adapter's
/// rule: a VCVS or a negative R / C / L is non-passive (named); an ideal
/// transformer is passive but not reciprocal. shortcut: the coupled-inductor
/// PSD test of the dsed adapter is not repeated here; a non-PSD coupling
/// reads passive (Lemke then refuses at a ray instead of enumerating) —
/// upgrade by sharing that test when a coupled circuit runs 'lcp' on pwl.
[[nodiscard]] inline events::PassivityClass passivity_of(
    const topology::Graph& graph, const DevicePool& pool) {
    using K = DevicePool::StoredKind;
    events::PassivityClass out;
    for (Index b = 0; b < graph.num_branches(); ++b) {
        if (!pool.is_registered(b)) continue;
        const K kind = pool.kind_of(b);
        const bool neg =
            (kind == K::Resistor && pool.resistor_params(b).G < Real{0})
            || (kind == K::Capacitor && pool.capacitor_params(b).C < Real{0})
            || (kind == K::Inductor && pool.inductor_params(b).L < Real{0});
        if (kind == K::VCVS || neg)
            return {std::string(graph.branch_name(b)),
                    std::string(stored_kind_name(kind)), {}, {}};
        if (kind == K::IdealTransformer && out.nonreciprocal_device.empty()) {
            out.nonreciprocal_device = std::string(graph.branch_name(b));
            out.nonreciprocal_kind = std::string(stored_kind_name(kind));
        }
    }
    return out;
}

/// Why `mode_selection='lcp'` would refuse this CIRCUIT on `pwl` (the
/// circuit half of run_transient's setup refusals; the option half —
/// max_event_iterations = 0 — and the engine are the caller's):
/// `reason` is "" (it applies), "no_diodes", "gated" (`device` named) or
/// "newton". It is what `mode_selection='auto'` reads; a test pins it to
/// the run's own refusals.
struct LcpCircuitRefusal {
    std::string reason;
    std::string device;
};
[[nodiscard]] inline LcpCircuitRefusal lcp_circuit_refusal(
    const topology::Graph& graph, const DevicePool& pool) {
    const DiodeEventState diodes{graph, pool};
    if (diodes.num_diodes() == 0) return {"no_diodes", {}};
    if (diodes.num_gated() > 0) {
        for (const auto& e : diodes.entries())
            if (e.gate != models::SwitchedDiode::Gate::None)
                return {"gated", std::string(graph.branch_name(e.branch_id))};
    }
    if (pool.requires_newton()) return {"newton", {}};
    return {};
}

/// The engine's own law on a solved state (the judge of D6 step 4 on
/// `pwl`): 1 when every diode obeys the state `on[j]` it was solved under
/// — ON: i = g_on·(v − V_f) ≥ −tol·iscale; OFF: v − V_on ≤ tol·vscale,
/// V_on = SwitchedDiode::turn_on_voltage. `worst` (volts: an ON
/// violation as −i/g_on) and `worst_j` name the worst violation.
inline int judge_mode(const DiodeEventState& diodes, const std::vector<char>& on,
                      const Vector& x, const events::CircuitScale& sc, Real tol,
                      Real* worst = nullptr, int* worst_j = nullptr,
                      const std::vector<Real>* i_res = nullptr) {
    const auto& es = diodes.entries();
    if (on.size() != es.size())
        throw std::logic_error("pwl::judge_mode: the mode has " + std::to_string(on.size()) +
                               " entries for " + std::to_string(es.size()) + " diodes");
    Real w = Real{0};
    int wj = -1;
    bool ok = true;
    for (std::size_t j = 0; j < es.size(); ++j) {
        const auto& d = es[j];
        const auto p = d.params();
        // the law's own reading: v_a − v_k, or V_f + i_s for an ON
        // branch-form diode (g_on = 1 there: i is the solved current)
        const Real v = d.law_voltage(x, on[j] != 0);
        Real viol;
        bool bad;
        if (on[j]) {
            const Real i = models::SwitchedDiode::branch_current(true, v, p);
            bad = -i > tol * sc.iscale && !(i_res && -i <= (*i_res)[j]);
            viol = -i / p.g_on;
        } else {
            viol = v - models::SwitchedDiode::turn_on_voltage(p);
            bad = viol > tol * sc.vscale;
        }
        if (bad) ok = false;
        if (viol > w) { w = viol; wj = static_cast<int>(j); }
    }
    if (worst) *worst = w;
    if (worst_j) *worst_j = wj;
    return ok ? 1 : 0;
}

inline int PwlModePorts::judge_resolved(const DiodeEventState& diodes,
                                        const std::vector<char>& on,
                                        const topology::SwitchStateMask& mask, Real dt,
                                        const Vector& b_extra, const Vector& x,
                                        const events::CircuitScale& sc, Real tol) {
    if (judge_mode(diodes, on, x, sc, tol) == 1) return 1;
    // a floating island: the bare factor is conditioned by 1/g_off there and its
    // estimate is no resolution (review); the fixed limit stands
    if (has_islands(mask)) return 0;
    current_resolution(diodes, on, mask, dt, b_extra, x, res_);
    const int c = judge_mode(diodes, on, x, sc, tol, nullptr, nullptr, &res_);
    resolution_passes_ += static_cast<Size>(c == 1);
    return c;
}

/// The LCP of one decision site, engine-neutral (add-complementarity-mode-
/// selection task 4.2; add-branch-form-ideal-switch 6.1). The site solves
/// J(mask, for_dt)·s = −(b_c + b_extra) through `cache.solve_at` — pwl's
/// trapezoidal step, a restart stage on the factor of 2γh, a split sub-step,
/// the static step (for_dt = 0); trbdf2 calls it with its own stage's
/// (mask, dt, b_extra). `mask_of(on)` overlays diode bits `on` (diode order)
/// on the site's gates; `prev_on` the bits the site starts from; `x0` the
/// state at its start (the circuit scales); `h_site` the step the tie
/// tolerance divides by. The selector poses every pass on the site's own
/// (Z, u) (DECISIONS F2); an ideal diode is cut out of it (OFF coordinates);
/// the judge reads the engine's own solve of each candidate.
/// `Z`, `u`, `xj`, `coords`: caller scratch (no allocation once sized).
/// `x_site` (optional, added for pwl's cost: branch-form DECISIONS #40): the caller's
/// own solve of the site's system under the start mask, given only when no
/// ideal diode is ON in `prev_on` (the start mask is then the posed one);
/// the port voltages are read from it instead of solving again.
template <class MaskOf>
[[nodiscard]] events::ModeSelection select_site(
    events::ModeSelector& sel, PwlModePorts& ports, const PwlStateSpaceCache& cache,
    const DiodeEventState& diodes, MaskOf&& mask_of, const std::vector<char>& prev_on,
    const Vector& x0, Real for_dt, Real h_site, const Vector& b_extra,
    DenseMatrix& Z, Vector& u, Vector& xj, std::vector<char>& coords,
    const Vector* x_site = nullptr, const Vector* b_next = nullptr) {
    coords.assign(prev_on.size(), 0);
    for (std::size_t j = 0; j < prev_on.size(); ++j) {
        coords[j] = ports.ideal(j) ? 0 : prev_on[j];
        if (coords[j] != prev_on[j]) x_site = nullptr;   // posed mask != start mask
    }
    const auto mask0 = mask_of(coords);
    const auto sc = ports.scale(x0);
    bool have_site = false, have_next = false;
    DenseMatrix Zn;   // the next step's port (tie passes only: no allocation otherwise)
    Vector un;
    auto port_at = [&](Real h, DenseMatrix& Zp, Vector& up) {
        // stepper DECISIONS 39: a tie pass (h > h_site) is posed on the next
        // step itself when the caller gives its b_extra (trbdf2 'lcp'): the
        // tied gaps then carry the step's first-order terms, the mode the
        // step's crossing test accepts. Without it every pass is the site's
        // own (Z, u) (F2: pwl's site step is its horizon).
        if (b_next && h > h_site) {
            if (!have_next) {
                ports.site(mask0, h_site, *b_next, Zn, un, nullptr);
                have_next = true;
            }
            Zp = Zn;
            up = un;
            return;
        }
        if (!have_site) {
            ports.site(mask0, for_dt, b_extra, Z, u, x_site);
            have_site = true;
        }
        Zp = Z;
        up = u;
    };
    // F11: 'lcp' (the only path that sets gauge_release) judges against the
    // solve's own resolution; the default guard and 'shadow' keep the fixed limit
    auto judge = [&](const std::vector<char>& on) {
        const auto m = mask_of(on);
        cache.solve_at(m, for_dt, b_extra, xj);
        return sel.gauge_release
                   ? ports.judge_resolved(diodes, on, m, for_dt, b_extra, xj, sc, sel.tol)
                   : judge_mode(diodes, on, xj, sc, sel.tol);
    };
    // F9: the release is judged with the floating islands' KCL imposed (the
    // released mode holds an island whose common mode a bare factor rounds)
    auto releasable = [&](const std::vector<char>& on, std::size_t j) {
        if (!ports.pins_island(mask_of, on, j)) return false;
        std::vector<char> off = on;
        off[j] = 0;
        const auto m = mask_of(off);
        cache.solve_at(m, for_dt, b_extra, xj);
        if (ports.has_islands(m)) ports.correct(m, for_dt, b_extra, xj);
        return ports.judge_resolved(diodes, off, m, for_dt, b_extra, xj, sc, sel.tol) == 1;
    };
    return sel.select(ports.ports(), prev_on, port_at, h_site, sc, judge,
                      [](const std::vector<char>&, const std::vector<char>&) {
                          return std::numeric_limits<Real>::infinity();
                      },
                      releasable);
}

}  // namespace pulsim::pwl
