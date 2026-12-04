#pragma once

// A floating island's common mode after a solve that lost it (add-complementarity-mode-
// selection DECISIONS, "A floating island ... common mode"; fix/core-floating-inductor-island-
// split-sample; fix/core-floating-island-large-errors). An island's capacitor and tie stamps
// cancel in its summed KCL, so what is left, the currents through the resistors that leave
// it, = 0 at any h in any integrator when no current is injected into a node row. A solve
// whose C/h stamps dwarf the island's hold to ground loses that common mode at assembly
// (round-off ~eps·C/(h·g_hold)); `apply` solves the sum for the islands' uniform shifts α
// (L·α = R, L the Laplacian of the weak links: one exact Newton step, the links being
// linear) and removes them. Node voltages only: every differential quantity is untouched.
// The rule (`setup`) is shared by the fixed and the variable-step engines; the caller
// refuses runs with a current injected into a node row (b_extra_fn, device losses).

#include "pulsim/numeric/dense.hpp"
#include "pulsim/numeric/types.hpp"
#include "pulsim/pwl/device_pool.hpp"
#include "pulsim/pwl/diode_event_state.hpp"
#include "pulsim/pwl/history_state.hpp"
#include "pulsim/stamping/branch_coord.hpp"
#include "pulsim/topology/graph.hpp"

#include <array>
#include <vector>

namespace pulsim::step {

struct IslandCommonMode {
    std::vector<Index> sn;                    // node -> shifted unknown, -1: none
    std::vector<std::array<Index, 2>> rn;     // resistors with a shifted end
    std::vector<Index> rb;                    // their branches
    std::vector<Real> rg;                     // and conductances at setup
    DenseMatrix inv;                          // their Laplacian's inverse, once (no per-solve allocation)
    Vector sum, alpha;                        // the islands' summed KCL, their shifts

    // Once per run: true when some island is eligible (sn, the inverse and the buffers set).
    bool setup(const topology::Graph& graph, const pwl::DevicePool& pool, const pwl::HistoryState& history,
               const pwl::DiodeEventState& diodes) {
        using K = pwl::DevicePool::StoredKind;
        rn.clear();
        rb.clear();
        rg.clear();
        bool cand = false;
        for (const auto& e : history.entries()) cand = cand || (e.kind == K::Capacitor && e.from >= 0 && e.to >= 0);
        if (!cand) return false;
        const Index nn = graph.num_nodes();
        std::vector<Index> up(static_cast<Size>(nn) + 1);   // union-find, slot nn = ground
        for (Index v = 0; v <= nn; ++v) up[static_cast<Size>(v)] = v;
        auto find = [&](Index v) {
            v = v >= 0 && v < nn ? v : nn;
            while (up[static_cast<Size>(v)] != v) v = up[static_cast<Size>(v)] = up[static_cast<Size>(up[static_cast<Size>(v)])];
            return v;
        };
        std::vector<Index> res, lb, bad;   // resistor, inductor branches; ends of a device not modelled
        std::vector<char> tied(static_cast<Size>(nn) + 1, 0);   // per root: a capacitor or source ties it
        for (Index bi = 0; bi < graph.num_branches(); ++bi) {
            const auto& br = graph.branch(bi);
            const K k = pool.is_registered(bi) ? pool.kind_of(bi) : K::VoltageSource;
            // a device that reads a node other than its two ends (a gate, a controlled source's
            // control, a machine) would keep the unshifted reading: no correction in the run
            if (!(k == K::Resistor || k == K::Capacitor || k == K::VoltageSource || k == K::PWMVoltageSource ||
                  k == K::SineVoltageSource || k == K::PulseVoltageSource || k == K::Inductor ||
                  k == K::SaturableInductor || k == K::Switch || k == K::Diode || k == K::NonlinearDiode ||
                  k == K::ShockleyDiode || k == K::LauritzenDiode || k == K::NonlinearCapacitor ||
                  k == K::CurrentSource || k == K::SineCurrentSource || k == K::PulseCurrentSource ||
                  k == K::PwlCurrentSource)) return false;
            if (k == K::Resistor) {
                res.push_back(bi);
            } else if (k == K::Inductor || k == K::SaturableInductor) {
                lb.push_back(bi);
            } else if (k == K::Capacitor || k == K::VoltageSource || k == K::PWMVoltageSource ||
                       k == K::SineVoltageSource || k == K::PulseVoltageSource) {
                up[static_cast<Size>(find(br.from))] = find(br.to);   // a tie
                tied[static_cast<Size>(find(br.from))] = 1;
            } else {
                bad.push_back(br.from);   // any other device: its island is not shifted
                bad.push_back(br.to);
            }
        }
        for (const auto& d : diodes.entries()) {
            bad.push_back(d.from);
            bad.push_back(d.to);
        }
        const Index g0 = find(nn);
        // an inductor (a coupled winding too) ties a node no tie holds (`lt`) into its other
        // end's island: both ends shift alike, so its voltage, current and mutual terms are
        // untouched and its current cancels in the sum. To ground, or between two tied
        // islands (each loses its own common mode), it is not modelled.
        std::vector<char> lt(static_cast<Size>(nn) + 1, 0);
        for (Index v = 0; v < nn; ++v) tied[static_cast<Size>(find(v))] |= tied[static_cast<Size>(v)];
        for (const Index bi : lb) {
            const Index a = graph.branch(bi).from, b = graph.branch(bi).to, fa = find(a), fb = find(b);
            if (fa == g0 || fb == g0 || (fa != fb && tied[static_cast<Size>(fa)] && tied[static_cast<Size>(fb)])) {
                bad.push_back(a);
                bad.push_back(b);
                continue;
            }
            if (!tied[static_cast<Size>(fa)]) lt[static_cast<Size>(a)] = 1;
            if (!tied[static_cast<Size>(fb)]) lt[static_cast<Size>(b)] = 1;
            up[static_cast<Size>(fa)] = fb;
            tied[static_cast<Size>(fb)] |= tied[static_cast<Size>(fa)];
        }
        // such a node keeps its own KCL under the shift only if its resistors stay in the island
        for (const Index bi : res) {
            const Index a = graph.branch(bi).from, b = graph.branch(bi).to;
            const bool la = a >= 0 && lt[static_cast<Size>(a)], lbn = b >= 0 && lt[static_cast<Size>(b)];
            if ((la || lbn) && find(a) != find(b)) {
                bad.push_back(a);
                bad.push_back(b);
            }
        }
        // weak components: the islands joined by resistors, ground left out
        std::vector<Index> cu(static_cast<Size>(nn) + 1);
        for (Index v = 0; v <= nn; ++v) cu[static_cast<Size>(v)] = v;
        auto cfind = [&](Index v) {
            while (cu[static_cast<Size>(v)] != v) v = cu[static_cast<Size>(v)] = cu[static_cast<Size>(cu[static_cast<Size>(v)])];
            return v;
        };
        for (const Index bi : res) {
            const Index a = find(graph.branch(bi).from), b = find(graph.branch(bi).to);
            if (a != g0 && b != g0) cu[static_cast<Size>(cfind(a))] = cfind(b);
        }
        // per component: 1 floating capacitor, 2 a resistor to ground, 4 a device not modelled
        std::vector<char> fl(static_cast<Size>(nn) + 1, 0);
        for (const auto& e : history.entries()) {
            const Index r = find(e.from);
            if (e.kind == K::Capacitor && r != g0) fl[static_cast<Size>(cfind(r))] |= 1;
        }
        for (const Index bi : res) {
            const Index a = find(graph.branch(bi).from), b = find(graph.branch(bi).to);
            if ((a == g0) != (b == g0)) fl[static_cast<Size>(cfind(a == g0 ? b : a))] |= 2;
        }
        for (const Index v : bad) {
            const Index r = find(v);
            if (r != g0) fl[static_cast<Size>(cfind(r))] |= 4;
        }
        std::vector<Index> id(static_cast<Size>(nn) + 1, -1);   // island root -> unknown
        Index k = 0;
        sn.assign(static_cast<Size>(nn), -1);
        for (Index v = 0; v < nn; ++v) {
            const Index r = find(v);
            if (r == g0 || fl[static_cast<Size>(cfind(r))] != 3) continue;
            if (id[static_cast<Size>(r)] == -1) id[static_cast<Size>(r)] = k++;
            sn[static_cast<Size>(v)] = id[static_cast<Size>(r)];
        }
        if (k == 0) return false;
        auto sn_of = [&](Index v) { return v >= 0 && v < nn ? sn[static_cast<Size>(v)] : Index{-1}; };
        DenseMatrix lap = DenseMatrix::Zero(k, k);
        for (const Index bi : res) {
            const Index a = graph.branch(bi).from, b = graph.branch(bi).to;
            const Index sa = sn_of(a), sb = sn_of(b);
            if (sa == sb) continue;   // ground to ground, or inside one island: cancels
            const Real g = pool.resistor_params(bi).G;
            if (sa >= 0) lap(sa, sa) += g;
            if (sb >= 0) lap(sb, sb) += g;
            if (sa >= 0 && sb >= 0) {
                lap(sa, sb) -= g;
                lap(sb, sa) -= g;
            }
            rn.push_back({a, b});
            rb.push_back(bi);
            rg.push_back(g);
        }
        Eigen::LDLT<DenseMatrix> f(lap);   // SPD: every component reaches ground
        if (f.info() != Eigen::Success) return false;
        inv = f.solve(DenseMatrix::Identity(k, k));
        sum.resize(k);
        alpha.resize(k);
        return inv.allFinite();
    }

    // The islands' summed KCL at x, then their shifts.
    void apply(Vector& x, const pwl::DevicePool& pool) {
        sum.setZero();
        const Index nn = static_cast<Index>(sn.size());
        auto sn_of = [&](Index v) { return v >= 0 && v < nn ? sn[static_cast<Size>(v)] : Index{-1}; };
        auto add = [&](Index a, Index b, Real i) {   // i leaves a, enters b
            if (sn_of(a) >= 0) sum[sn_of(a)] += i;
            if (sn_of(b) >= 0) sum[sn_of(b)] -= i;
        };
        for (Size j = 0; j < rg.size(); ++j) {
            // a hook changed the resistor (refactor_parametric): the inverse is stale, no shift
            if (pool.resistor_params(rb[j]).G != rg[j]) return;
            const Index a = rn[j][0], b = rn[j][1];
            add(a, b, rg[j] * (stamping::read_node_voltage(x, a) - stamping::read_node_voltage(x, b)));
        }
        alpha.noalias() = inv * sum;
        for (Index v = 0; v < nn; ++v) {
            if (sn[static_cast<Size>(v)] >= 0) x[v] -= alpha[sn[static_cast<Size>(v)]];
        }
    }
};

}  // namespace pulsim::step
