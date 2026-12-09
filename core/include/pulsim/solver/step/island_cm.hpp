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
// refuses runs with a current injected into a node row (b_extra_fn, device losses). An island
// held by resistors that the rule finds but does not correct gets one note (`notes`), so the
// run can say which node voltages to ground are not trustworthy (DECISIONS: the refused
// classes' common-mode equations need the joining inductors' stage conductance).

#include "pulsim/numeric/dense.hpp"
#include "pulsim/numeric/types.hpp"
#include "pulsim/pwl/device_pool.hpp"
#include "pulsim/pwl/diode_event_state.hpp"
#include "pulsim/pwl/history_state.hpp"
#include "pulsim/stamping/branch_coord.hpp"
#include "pulsim/topology/graph.hpp"
#include "pulsim/topology/switch_state.hpp"

#include <algorithm>
#include <array>
#include <string>
#include <vector>

namespace pulsim::step {

struct IslandCommonMode {
    std::vector<Index> sn;                    // node -> shifted unknown, -1: none
    std::vector<std::array<Index, 2>> rn;     // resistors with a shifted end
    std::vector<Index> rb;                    // their branches
    std::vector<Real> rg;                     // and conductances at setup
    DenseMatrix inv;                          // their Laplacian's inverse, once (no per-solve allocation)
    Vector sum, alpha;                        // the islands' summed KCL, their shifts
    // `pinned` rows: a node only an inductor brings in, with a resistor out of the island
    // (`loose`), shifts by w = g_in / (g_in + g_out) of its island's shift, g_in its resistors
    // into the island plus its inner diodes' conductance in the row's mode
    struct Dio { Size bit; Real g_on, g_off; };
    std::vector<Index> loose;
    std::vector<Real> l_gin, l_gout;
    std::vector<std::vector<Dio>> l_dio;
    std::vector<Real> w;                      // per node: its share of the island's shift
    DenseMatrix lw;                           // the weighted crossing matrix, per row
    Eigen::FullPivLU<DenseMatrix> lu;
    std::vector<std::string> notes;           // a caller's buffer for setup's notes (no extra local)

    // Once per run: true when some island is eligible (sn, the inverse and the buffers set).
    // run_refusal: why the run takes no correction at all (a b_extra_fn, device losses), or null.
    // notes: one line per island found but not corrected (switch / diode islands are left to
    // the floating-bridge path and not noted).
    // inner: a switch or diode with both ends in one island is inside it (it reads only their
    // difference). Taken by the fixed engine's cut rows and by every trbdf2 row (shifted in
    // place: the next step's crossing signal reads v(a) - v(k) of the shifted row, equal up to
    // one rounding per node; each new solve is decided unshifted); the fixed engine's split
    // pieces keep it off.
    // pinned: the fixed engine's ε right-limit rows (their inductor currents pinned): a loose
    // node is shifted by its weight (apply's mask) instead of refusing the island.
    bool setup(const topology::Graph& graph, const pwl::DevicePool& pool, const pwl::HistoryState& history,
               const pwl::DiodeEventState& diodes, const char* run_refusal = nullptr,
               std::vector<std::string>* notes = nullptr, bool inner = false, bool pinned = false) {
        using K = pwl::DevicePool::StoredKind;
        rn.clear();
        rb.clear();
        rg.clear();
        loose.clear();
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
        std::vector<Index> res, lb;   // resistor, inductor branches
        // the ends of a device the shift does not model, why (a flag bit below) and which branch
        struct Bad { Index node; char why; Index branch; };
        std::vector<Bad> bad;
        Index odd = -1;   // a device that reads a node other than its two ends: no correction in the run
        std::vector<char> tied(static_cast<Size>(nn) + 1, 0);   // per root: a capacitor or source ties it
        for (Index bi = 0; bi < graph.num_branches(); ++bi) {
            const auto& br = graph.branch(bi);
            const K k = pool.is_registered(bi) ? pool.kind_of(bi) : K::VoltageSource;
            // a gate, a controlled source's control, a machine would keep the unshifted reading
            if (!(k == K::Resistor || k == K::Capacitor || k == K::VoltageSource || k == K::PWMVoltageSource ||
                  k == K::SineVoltageSource || k == K::PulseVoltageSource || k == K::Inductor ||
                  k == K::SaturableInductor || k == K::Switch || k == K::Diode || k == K::NonlinearDiode ||
                  k == K::ShockleyDiode || k == K::LauritzenDiode || k == K::NonlinearCapacitor ||
                  k == K::CurrentSource || k == K::SineCurrentSource || k == K::PulseCurrentSource ||
                  k == K::PwlCurrentSource)) {
                if (notes == nullptr) return false;
                if (odd < 0) odd = bi;
                if (k == K::VCCS || k == K::CCCS) {   // a current into its output's island: noted
                    bad.push_back({br.from, 64, bi});
                    bad.push_back({br.to, 64, bi});
                } else {   // it may hold the island: a tie; a controlled voltage on it is noted,
                    // a transistor, transformer or machine is not (its island is not modelled here)
                    up[static_cast<Size>(find(br.from))] = find(br.to);
                    bad.push_back({br.from, static_cast<char>(k == K::VCVS || k == K::CCVS ? 64 : 8), bi});
                }
                continue;
            }
            if (k == K::Resistor) {
                res.push_back(bi);
            } else if (k == K::Inductor || k == K::SaturableInductor) {
                lb.push_back(bi);
            } else if (k == K::Capacitor || k == K::VoltageSource || k == K::PWMVoltageSource ||
                       k == K::SineVoltageSource || k == K::PulseVoltageSource) {
                up[static_cast<Size>(find(br.from))] = find(br.to);   // a tie
                tied[static_cast<Size>(find(br.from))] = 1;
            } else {   // any other device: its island is not shifted (a switch or diode: not noted)
                const char why = k == K::Switch || k == K::Diode || k == K::NonlinearDiode || k == K::ShockleyDiode ||
                                 k == K::LauritzenDiode ? 8 : 64;
                bad.push_back({br.from, why, bi});
                bad.push_back({br.to, why, bi});
            }
        }
        for (const auto& d : diodes.entries()) {
            bad.push_back({d.from, 8, d.branch_id});
            bad.push_back({d.to, 8, d.branch_id});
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
                const char why = fa == g0 || fb == g0 ? 4 : 16;
                bad.push_back({a, why, bi});
                bad.push_back({b, why, bi});
                continue;
            }
            if (!tied[static_cast<Size>(fa)]) lt[static_cast<Size>(a)] = 1;
            if (!tied[static_cast<Size>(fb)]) lt[static_cast<Size>(b)] = 1;
            up[static_cast<Size>(fa)] = fb;
            tied[static_cast<Size>(fb)] |= tied[static_cast<Size>(fa)];
        }
        // such a node keeps its own KCL under the shift only if its resistors stay in the island.
        // A pinned row (an ε solve: the inductor's current is held, so it carries nothing of
        // the lost common mode) keeps it by weight instead: the node follows its island by
        // g_in / (g_in + g_out), its resistors into the island and its diodes to it (their
        // mode is the row's) against its resistors out. A switch, a branch-form or Newton
        // diode on it: refused. (The flyback's second tie, on sec_pos: sec_gnd 3912 V off.)
        std::vector<char> lo(static_cast<Size>(nn) + 1, 0);   // a loose node, 2: refused
        for (const Index bi : res) {
            const Index a = graph.branch(bi).from, b = graph.branch(bi).to;
            const bool la = a >= 0 && lt[static_cast<Size>(a)], lbn = b >= 0 && lt[static_cast<Size>(b)];
            if ((la || lbn) && find(a) != find(b)) {
                if (pinned) {
                    if (la) lo[static_cast<Size>(a)] |= 1;
                    if (lbn) lo[static_cast<Size>(b)] |= 1;
                    continue;
                }
                bad.push_back({a, 32, bi});
                bad.push_back({b, 32, bi});
            }
        }
        for (Index bi = 0; pinned && bi < graph.num_branches(); ++bi) {
            const auto& br = graph.branch(bi);
            const K k = pool.is_registered(bi) ? pool.kind_of(bi) : K::VoltageSource;
            if (k == K::Resistor || k == K::Inductor || k == K::SaturableInductor) continue;
            bool plain = k == K::Diode;   // a plain PWL diode: its g by the row's mask
            for (const auto& d : diodes.entries()) {
                if (d.branch_id == bi) plain = plain && d.var < 0 && !d.ideal;
            }
            for (const Index v : {br.from, br.to}) {
                if (v >= 0 && lo[static_cast<Size>(v)] && !plain) {
                    lo[static_cast<Size>(v)] = 2;
                    bad.push_back({v, 32, bi});
                }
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
        // per component: 1 floating capacitor, 2 a resistor to ground; not modelled: 4 an inductor
        // to ground, 16 one between two tied islands, 32 a resistor from an inductor's untied node
        // out of the island, 64 another device (a current source), 8 a switch or diode (not noted)
        std::vector<char> fl(static_cast<Size>(nn) + 1, 0);
        for (const auto& e : history.entries()) {
            const Index r = find(e.from);
            if (e.kind == K::Capacitor && r != g0) fl[static_cast<Size>(cfind(r))] |= 1;
        }
        for (const Index bi : res) {
            const Index a = find(graph.branch(bi).from), b = find(graph.branch(bi).to);
            if ((a == g0) != (b == g0)) fl[static_cast<Size>(cfind(a == g0 ? b : a))] |= 2;
        }
        // an inner switch or diode is no reason (not in the flags, not in a note's reasons); a
        // transistor, transformer or machine (also flag 8, its ends joined above) stays one
        if (inner) {
            std::erase_if(bad, [&](const Bad& e) {
                const K k = pool.is_registered(e.branch) ? pool.kind_of(e.branch) : K::VoltageSource;
                return e.why == 8 && find(graph.branch(e.branch).from) == find(graph.branch(e.branch).to) &&
                       (k == K::Switch || k == K::Diode || k == K::NonlinearDiode || k == K::ShockleyDiode ||
                        k == K::LauritzenDiode);
            });
        }
        for (const auto& e : bad) {
            const Index r = find(e.node);
            if (r != g0) fl[static_cast<Size>(cfind(r))] |= e.why;
        }
        if (notes != nullptr) note(graph, find, cfind, fl, bad, g0, odd, run_refusal, *notes);
        if (odd >= 0 || run_refusal != nullptr) return false;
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
        w.assign(static_cast<Size>(nn), Real{1});
        l_gin.clear();
        l_gout.clear();
        l_dio.clear();
        for (Index v = 0; pinned && v < nn; ++v) {
            if (lo[static_cast<Size>(v)] != 1 || sn_of(v) < 0) continue;
            loose.push_back(v);
            Real gi = 0, go = 0;
            for (const Index bi : res) {
                const Index a = graph.branch(bi).from, b = graph.branch(bi).to;
                if (a != v && b != v) continue;
                (find(a) == find(b) ? gi : go) += pool.resistor_params(bi).G;
            }
            std::vector<Dio> dv;
            for (const auto& d : diodes.entries()) {
                if ((d.from == v || d.to == v) && find(d.from) == find(d.to)) dv.push_back({d.switch_idx, d.g_on, d.g_off});
            }
            l_gin.push_back(gi);
            l_gout.push_back(go);
            l_dio.push_back(std::move(dv));
        }
        if (!loose.empty()) lw.resize(k, k);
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

    // One note per component held to ground by resistors, with a floating capacitor, that is not
    // corrected (not one a switch or diode touches: the floating-bridge path's).
    template <class Find, class CFind, class Bad>
    static void note(const topology::Graph& graph, Find& find, CFind& cfind, const std::vector<char>& fl,
                     const std::vector<Bad>& bad, Index g0, Index odd, const char* run_refusal,
                     std::vector<std::string>& notes) {
        const Index nn = graph.num_nodes();
        auto bname = [&](Index bi) { return "'" + std::string(graph.branch_name(bi)) + "'"; };
        for (Index c = 0; c <= nn; ++c) {
            const char f = fl[static_cast<Size>(c)];
            if ((f & 3) != 3 || (f & 8) || (f == 3 && odd < 0 && run_refusal == nullptr)) continue;
            std::string nodes, why;
            for (Index v = 0; v < nn; ++v) {
                const Index r = find(v);
                if (r != g0 && cfind(r) == c) nodes += (nodes.empty() ? "" : ", ") + graph.node(v).name;
            }
            std::vector<Index> seen;
            for (const auto& e : bad) {
                const Index r = find(e.node);
                if (r == g0 || cfind(r) != c || std::find(seen.begin(), seen.end(), e.branch) != seen.end()) continue;
                seen.push_back(e.branch);
                why += why.empty() ? "" : "; ";
                why += e.why == 4  ? "inductor " + bname(e.branch) + " joins it to ground"
                     : e.why == 16 ? "inductor " + bname(e.branch) + " joins it to another floating capacitor island"
                     : e.why == 32 ? "resistor " + bname(e.branch) + " leaves it from a node held only through an inductor"
                                   : bname(e.branch) + " (a current source, a controlled source or a device the correction does not model) is on it";
            }
            if (odd >= 0) {
                why += why.empty() ? "" : "; ";
                why += bname(odd) + " in the run reads a node besides its own terminals";
            }
            if (run_refusal != nullptr) {
                why += why.empty() ? "" : "; ";
                why += std::string("the run has ") + run_refusal;
            }
            notes.push_back("node(s) " + nodes + " form a floating capacitor island (no capacitor or "
                "source ties it to ground), and its common-mode voltage is not corrected (" + why + "): each solve "
                "sets it only to the round-off of C/(h*g_hold), so their voltages to ground can be off by "
                "volts on short steps, and so can what a resistor or an inductor that leaves the island "
                "reads. The voltages across its capacitors and sources are not affected: read those, or "
                "tie the island to ground with a capacitor or a lower resistor.");
        }
    }

    // The islands' summed KCL at x, then their shifts. inj: the node rows' injected currents
    // (+inj draws its current out of the node), part of that sum; null: none.
    // mask: the row's mode (its diodes' bits), read for the loose nodes' weights.
    void apply(Vector& x, const pwl::DevicePool& pool, const Vector* inj = nullptr,
               const topology::SwitchStateMask* mask = nullptr) {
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
        for (Index v = 0; inj != nullptr && v < nn; ++v) {
            if (sn[static_cast<Size>(v)] >= 0) sum[sn[static_cast<Size>(v)]] += (*inj)[v];
        }
        if (loose.empty()) {
            alpha.noalias() = inv * sum;
            for (Index v = 0; v < nn; ++v) {
                if (sn[static_cast<Size>(v)] >= 0) x[v] -= alpha[sn[static_cast<Size>(v)]];
            }
            return;
        }
        for (Size i = 0; i < loose.size(); ++i) {
            Real gi = l_gin[i];
            for (const auto& d : l_dio[i]) gi += mask != nullptr && mask->get(d.bit) ? d.g_on : d.g_off;
            w[static_cast<Size>(loose[i])] = gi / (gi + l_gout[i]);
        }
        // Σ over a crossing resistor of G·(w_a·α_a − w_b·α_b) = the island's sum
        lw.setZero();
        auto wt = [&](Index v) { return v >= 0 && v < nn ? w[static_cast<Size>(v)] : Real{0}; };
        for (Size j = 0; j < rg.size(); ++j) {
            const Index a = rn[j][0], b = rn[j][1], sa = sn_of(a), sb = sn_of(b);
            if (sa >= 0) {
                lw(sa, sa) += rg[j] * wt(a);
                if (sb >= 0) lw(sa, sb) -= rg[j] * wt(b);
            }
            if (sb >= 0) {
                lw(sb, sb) += rg[j] * wt(b);
                if (sa >= 0) lw(sb, sa) -= rg[j] * wt(a);
            }
        }
        lu.compute(lw);
        if (!lu.isInvertible()) return;   // an island held only through its loose node: no shift
        alpha = lu.solve(sum);
        for (Index v = 0; v < nn; ++v) {
            if (sn[static_cast<Size>(v)] >= 0) x[v] -= alpha[sn[static_cast<Size>(v)]] * w[static_cast<Size>(v)];
        }
    }
};

}  // namespace pulsim::step
