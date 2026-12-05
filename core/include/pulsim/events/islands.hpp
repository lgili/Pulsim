#pragma once

// =============================================================================
// events/islands.hpp — floating islands of a diode port problem and the exact
// imposition of their KCL sums (add-complementarity-mode-selection DECISIONS
// #30 on dsed, F1 on pwl). Engine-neutral: the caller supplies the solves.
//
// An island is a set of nodes joined by strong elements (capacitors,
// inductors, sources, ON switches / diodes, resistors above `weak_g`) and
// tied to the rest only through weak conductances (OFF switches / diodes,
// resistors at or below `weak_g`). A factor rounds such an island's common
// mode to ε·(internal current)/G_boundary. Summed over the island's rows,
// every internal stamp (C/h included) cancels; the sum `g·s` built from the
// boundary branches alone is imposed exactly after each solve J·s = f:
//
//     σ = g·s − Σ_S f,   s −= w·σ/(g·w),   w = J⁻¹·e_ref
//
// Several islands are corrected jointly, K·α = σ with K(m, n) = g_m·w_n: K is
// the identity in exact arithmetic (disjoint islands), but behind a 1e7 Ω tie
// its off-diagonal rounding left two buses joined by 1 MΩ 6.5e-9 V off when
// corrected one after another; jointly ≤ 1.1e-14 V against a double-double
// reference (DECISIONS F1). A failed joint factor falls back to the
// sequential correction.
//
// No islands (empty list) when the circuit holds a device kind the rule does
// not classify (controlled sources, transformers, Newton devices).
// =============================================================================

#include "pulsim/numeric/dense.hpp"
#include "pulsim/numeric/types.hpp"
#include "pulsim/pwl/device_pool.hpp"
#include "pulsim/topology/graph.hpp"

#include <algorithm>
#include <cmath>
#include <unordered_map>
#include <utility>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include <Eigen/Dense>

namespace pulsim::events {

struct Island {
    Index ref = -1;                          ///< the correction's injection row (an island node)
    std::vector<std::pair<Index, Real>> g;   ///< (column, Σ boundary conductance), sorted
    std::vector<char> in;                    ///< in[node]: the node belongs to the island
    std::vector<Index> nodes;                ///< the island's nodes, ascending
};

/// The floating islands under `mask` (one bit per switch-kind branch, in
/// branch order). `weak_g` (S): resistors at or below it do not join an
/// island — 1e-3 on pwl (DECISIONS F1), 1e-6 on dsed (#30).
template <class Mask>
[[nodiscard]] std::vector<Island> find_islands(const topology::Graph& graph,
                                               const pwl::DevicePool& pool,
                                               const Mask& mask, Real weak_g) {
    std::vector<Island> out;
    const Index nn = graph.num_nodes();
    std::vector<Index> up(static_cast<std::size_t>(nn + 1));   // union-find; nn = ground
    for (Index i = 0; i <= nn; ++i) up[static_cast<std::size_t>(i)] = i;
    auto root = [&](Index i) {
        Index r = i < 0 ? nn : i;
        while (up[static_cast<std::size_t>(r)] != r) r = up[static_cast<std::size_t>(r)];
        return r;
    };
    auto join = [&](Index a, Index b) { up[static_cast<std::size_t>(root(a))] = root(b); };
    struct Weak { Index a, b; Real g; };
    std::vector<Weak> weak;
    using K = pwl::DevicePool::StoredKind;
    std::size_t sw = 0;
    for (Index b = 0; b < graph.num_branches(); ++b) {
        const auto& br = graph.branch(b);
        if (!pool.is_registered(b)) return out;
        const K kind = pool.kind_of(b);
        if (br.kind == topology::BranchKind::Switch) {
            const bool on = mask.get(sw++);
            if (kind != K::Diode && kind != K::Switch) return out;
            if (on) join(br.from, br.to);
            else weak.push_back({br.from, br.to, kind == K::Diode
                ? pool.diode_params(b).g_off : pool.switch_g_off(b)});
            continue;
        }
        switch (kind) {
        case K::Resistor: {
            const Real g = pool.resistor_params(b).G;
            if (std::abs(g) <= weak_g) weak.push_back({br.from, br.to, g});
            else join(br.from, br.to);
            break;
        }
        case K::Capacitor: case K::Inductor: case K::VoltageSource:
        case K::PWMVoltageSource: case K::SineVoltageSource: case K::PulseVoltageSource:
        case K::CurrentSource: case K::SineCurrentSource: case K::PulseCurrentSource:
        case K::PwlCurrentSource:
            // strong, or a source: no source sits on an island's boundary,
            // so its terms cancel in the KCL sum too
            join(br.from, br.to);
            break;
        default:
            return out;
        }
    }
    std::vector<Index> rt(static_cast<std::size_t>(nn));
    std::unordered_map<Index, Index> size;
    for (Index i = 0; i < nn; ++i) ++size[rt[static_cast<std::size_t>(i)] = root(i)];
    const Index gr = root(-1);
    std::unordered_map<Index, std::size_t> slot;
    for (Index i = 0; i < nn; ++i) {
        const Index r = rt[static_cast<std::size_t>(i)];
        if (r == gr || size[r] < 2) continue;   // grounded, or nothing internal to cancel
        auto [s, fresh] = slot.try_emplace(r, out.size());
        if (fresh) {
            out.emplace_back();
            out.back().ref = i;
            out.back().in.assign(static_cast<std::size_t>(nn), 0);
        }
        out[s->second].in[static_cast<std::size_t>(i)] = 1;
        out[s->second].nodes.push_back(i);
    }
    for (auto& isl : out) {
        std::unordered_map<Index, Real> col;
        for (const auto& w : weak) {
            const bool ia = w.a >= 0 && isl.in[static_cast<std::size_t>(w.a)];
            const bool ib = w.b >= 0 && isl.in[static_cast<std::size_t>(w.b)];
            if (ia == ib) continue;   // internal, or not touching the island
            const Index i = ia ? w.a : w.b, o = ia ? w.b : w.a;
            col[i] += w.g;
            if (o >= 0) col[o] -= w.g;
        }
        isl.g.assign(col.begin(), col.end());
        std::sort(isl.g.begin(), isl.g.end());   // a fixed summation order
    }
    std::erase_if(out, [](const Island& isl) { return isl.g.empty(); });
    return out;
}

/// False when no switch mask can leave an island: every node reaches ground through
/// elements find_islands joins whatever the switches do (resistors above `weak_g`,
/// capacitors, inductors, sources), or the circuit has a kind it does not classify.
/// Once per circuit, so a run without a possible group scans none of its rows.
[[nodiscard]] inline bool may_have_islands(const topology::Graph& graph,
                                           const pwl::DevicePool& pool, Real weak_g) {
    using K = pwl::DevicePool::StoredKind;
    const Index nn = graph.num_nodes();
    std::vector<Index> up(static_cast<std::size_t>(nn + 1));
    for (Index i = 0; i <= nn; ++i) up[static_cast<std::size_t>(i)] = i;
    auto root = [&](Index i) {
        Index r = i < 0 ? nn : i;
        while (up[static_cast<std::size_t>(r)] != r) r = up[static_cast<std::size_t>(r)];
        return r;
    };
    for (Index b = 0; b < graph.num_branches(); ++b) {
        const auto& br = graph.branch(b);
        if (!pool.is_registered(b)) return false;
        const K kind = pool.kind_of(b);
        if (br.kind == topology::BranchKind::Switch) {
            if (kind != K::Diode && kind != K::Switch) return false;
            continue;
        }
        switch (kind) {
        case K::Resistor:
            if (std::abs(pool.resistor_params(b).G) <= weak_g) break;
            [[fallthrough]];
        case K::Capacitor: case K::Inductor: case K::VoltageSource:
        case K::PWMVoltageSource: case K::SineVoltageSource: case K::PulseVoltageSource:
        case K::CurrentSource: case K::SineCurrentSource: case K::PulseCurrentSource:
        case K::PwlCurrentSource:
            up[static_cast<std::size_t>(root(br.from))] = root(br.to);
            break;
        default:
            return false;
        }
    }
    const Index g = root(-1);
    for (Index i = 0; i < nn; ++i)
        if (root(i) != g) return true;
    return false;
}

/// The island of `mask` whose potential is held most weakly against its own
/// internal conductances: ratio = g_int / g_b, g_int the largest conductance
/// inside it (an ON switch / diode, a resistor above `weak_g`; branch-form
/// elements carry none), g_b the sum of its ties. Every solve forms the
/// island's common mode as the difference of g_int-sized entries, so it is
/// off by about eps·ratio relative (fix-weakly-tied-floating-group). ratio
/// 0: no island, or a circuit find_islands does not classify.
struct WeakGroup {
    Real g_int = Real{0}, g_b = Real{0}, ratio = Real{0};
    std::vector<Index> nodes;
};

/// One island's measure (find_islands' `weak_g`; `isl` from it on `mask`).
template <class Mask>
[[nodiscard]] WeakGroup weak_group_of(const topology::Graph& graph, const pwl::DevicePool& pool,
                                      const Mask& mask, const Island& isl, Real weak_g) {
    using K = pwl::DevicePool::StoredKind;
    Real gb = Real{0}, gi = Real{0};
    for (const auto& [j, g] : isl.g)
        if (isl.in[static_cast<std::size_t>(j)]) gb += g;
    std::size_t sw = 0;
    for (Index b = 0; b < graph.num_branches(); ++b) {
        const auto& br = graph.branch(b);
        const bool is_sw = br.kind == topology::BranchKind::Switch;
        const bool on = is_sw && mask.get(sw++);
        if (br.from < 0 || br.to < 0 || !isl.in[static_cast<std::size_t>(br.from)]
            || !isl.in[static_cast<std::size_t>(br.to)] || pool.is_branch_form(b))
            continue;
        const K kind = pool.kind_of(b);
        if (on) gi = std::max(gi, kind == K::Diode ? pool.diode_params(b).g_on : pool.switch_g_on(b));
        else if (!is_sw && kind == K::Resistor && std::abs(pool.resistor_params(b).G) > weak_g)
            gi = std::max(gi, std::abs(pool.resistor_params(b).G));
    }
    return {gi, gb, gb > Real{0} ? gi / gb : Real{0}, isl.nodes};
}

template <class Mask>
[[nodiscard]] WeakGroup weakest_group(const topology::Graph& graph, const pwl::DevicePool& pool,
                                      const Mask& mask, Real weak_g) {
    WeakGroup w;
    for (const auto& isl : find_islands(graph, pool, mask, weak_g)) {
        auto m = weak_group_of(graph, pool, mask, isl, weak_g);
        if (m.ratio > w.ratio) w = std::move(m);
    }
    return w;
}

/// "the node group {x, y, z} is joined inside by up to 1e+06 S but tied to the
/// rest of the circuit by 2e-09 S in all (ratio 5e+14)": the refusals' and the
/// warning's common sentence.
[[nodiscard]] inline std::string describe_weak_group(const topology::Graph& graph,
                                                     const WeakGroup& w) {
    std::string names;
    for (const Index v : w.nodes) {
        const auto& nm = graph.node(v).name;
        names += (names.empty() ? "" : ", ") + (nm.empty() ? "n" + std::to_string(v) : std::string(nm));
    }
    char buf[200];
    std::snprintf(buf, sizeof buf, "} is joined inside by up to %.3g S but tied to the rest of the "
                  "circuit by %.3g S in all (ratio %.3g)", w.g_int, w.g_b, w.ratio);
    return "the node group {" + names + buf;
}

/// g·s: the island's KCL sum of a solution s.
[[nodiscard]] inline Real island_dot(const Island& isl, const Vector& s) {
    Real a = Real{0};
    for (const auto& [j, g] : isl.g) a += g * s[j];
    return a;
}

/// Σ over the island's rows of a (+ b), summed exactly (Neumaier): the rows
/// are O(C/h·v) and cancel to the island's net.
[[nodiscard]] inline Real island_exact_sum(const Island& isl, const Vector& a,
                                           const Vector* b = nullptr) {
    Real s = Real{0}, c = Real{0};
    auto add = [&](Real v) {
        const Real t = s + v;
        c += std::abs(s) >= std::abs(v) ? (s - t) + v : (v - t) + s;
        s = t;
    };
    for (const Index i : isl.nodes) {
        add(a[i]);
        if (b) add((*b)[i]);
    }
    return s + c;
}

/// Σ_S of −E_j, E_j the unit current injected into `anode` and drawn from
/// `cathode` (ground: −1).
[[nodiscard]] inline Real island_unit_sum(const Island& isl, Index anode, Index cathode) {
    return Real((cathode >= 0 && isl.in[static_cast<std::size_t>(cathode)]) ? 1 : 0)
         - Real((anode >= 0 && isl.in[static_cast<std::size_t>(anode)]) ? 1 : 0);
}

/// The correction of one (mask, matrix): `prepare` once, then `fix` after
/// every solve J·s = f on that matrix.
class IslandCorrection {
public:
    /// `solve_ref(ref, w)` fills w = J⁻¹·e_ref for an island's reference row.
    template <class SolveRef>
    void prepare(const std::vector<Island>& isl, SolveRef&& solve_ref) {
        ws_.resize(isl.size());
        kap_.resize(isl.size());
        for (std::size_t m = 0; m < isl.size(); ++m) {
            solve_ref(isl[m].ref, ws_[m]);
            kap_[m] = island_dot(isl[m], ws_[m]);
        }
        joint_ok_ = false;
        if (isl.size() > 1) {
            const auto k = static_cast<Index>(isl.size());
            DenseMatrix K(k, k);
            for (Index m = 0; m < k; ++m)
                for (Index n = 0; n < k; ++n)
                    K(m, n) = island_dot(isl[static_cast<std::size_t>(m)],
                                         ws_[static_cast<std::size_t>(n)]);
            if (K.allFinite()) {
                K_ = K;
                joint_lu_.compute(K);
                // a K singular to round-off admits a huge a with a small
                // residual (review of slice 5): the joint solve needs a real rcond
                joint_ok_ = std::isfinite(joint_lu_.rcond()) && joint_lu_.rcond() > Real{1e-12};
            }
        }
    }

    /// Impose each island's KCL sum on s, a solution of J·s = f with
    /// Σ_S f = src(island); `base` (optional) is added to s inside the sum
    /// (a solve for an increment δ = s − base).
    template <class Src>
    void fix(const std::vector<Island>& isl, Vector& s, Src&& src,
             const Vector* base = nullptr) {
        auto sigma = [&](std::size_t m) {
            Real sig = island_dot(isl[m], s) - src(isl[m]);
            if (base) sig += island_dot(isl[m], *base);
            return sig;
        };
        if (isl.size() > 1 && joint_ok_) {
            Vector sig(static_cast<Index>(isl.size()));
            for (std::size_t m = 0; m < isl.size(); ++m) sig[static_cast<Index>(m)] = sigma(m);
            const Vector a = joint_lu_.solve(sig);
            // rcond > 0 admits a K singular to round-off: a solve that does not
            // reproduce σ takes the sequential correction instead
            if (a.allFinite() && (K_ * a - sig).norm() <= Real{1e-8} * sig.norm()) {
                for (std::size_t m = 0; m < isl.size(); ++m) s -= ws_[m] * a[static_cast<Index>(m)];
                fixes_ += isl.size();
                return;
            }
        }
        // Sequential (Gauss–Seidel) sweeps: one is exact for a single island;
        // coupled islands sweep until every correctable sum is within 1e-8 of
        // its first value, and a sum still off is an error, never a silent
        // KCL violation (review of slice 5).
        // a sum cannot fall below the rounding of its own terms: the floor
        // is 1e3·u times the scale of island_dot itself, Σ|g_j|(|s_j|+|base_j|)
        // + |src| (amperes, like σ)
        auto floor_of = [&](std::size_t m) {
            Real a = std::abs(src(isl[m]));
            for (const auto& [j, g] : isl[m].g)
                a += std::abs(g) * (std::abs(s[j]) + (base ? std::abs((*base)[j]) : Real{0}));
            return Real{1e3} * std::numeric_limits<Real>::epsilon() * a;
        };
        Real sig0 = Real{0}, worst = Real{0}, tol = Real{0};
        for (int sweep = 0; sweep < 16; ++sweep) {
            worst = Real{0};
            for (std::size_t m = 0; m < isl.size(); ++m) {
                if (!(kap_[m] != Real{0} && std::isfinite(kap_[m]))) continue;
                const Real sig = sigma(m);
                const Real e = std::isfinite(sig) ? std::abs(sig) : std::numeric_limits<Real>::infinity();
                if (sweep == 0) sig0 = std::max(sig0, e);
                else worst = std::max(worst, e - floor_of(m));
                if (sweep == 0 || std::abs(sig) > std::max(tol, floor_of(m))) {
                    s -= ws_[m] * (sig / kap_[m]);
                    ++fixes_;
                }
            }
            tol = Real{1e-8} * sig0;
            if (isl.size() == 1 || !(sig0 > Real{0})) return;
            if (sweep > 0 && worst <= tol) return;
        }
        if (!(worst <= tol)) {
            char buf[160];
            std::snprintf(buf, sizeof buf,
                          "floating islands: the coupled KCL sums of %zu islands could not be "
                          "imposed (residual %.3e of %.3e)", isl.size(), worst, sig0);
            throw std::runtime_error(buf);
        }
    }

    /// Islands corrected so far (one per island and fix).
    [[nodiscard]] Size fixes() const noexcept { return fixes_; }

private:
    std::vector<Vector> ws_;
    std::vector<Real> kap_;
    Eigen::PartialPivLU<DenseMatrix> joint_lu_;
    DenseMatrix K_;
    bool joint_ok_ = false;
    Size fixes_ = 0;
};

}  // namespace pulsim::events
