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
#include <cmath>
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
    // `pinned` rows: in an island with a node only an inductor brings in and a resistor ties
    // to ground (`loose`), every such winding-only node v (`u_node`) keeps its own KCL (its
    // inductor's current is held): it shifts by w_v of its island's shift, with
    // (Σ G at v)·w_v = Σ G·w_u over its resistors and diodes into the island (w_u = 1 at a
    // core node), the diodes' G by the row's mode, read live (a hook, a g_on re-fit).
    struct WEdge { Index u; Index nb; Index br; Index dio; bool in; };   // dio >= 0: a diode entry
    std::vector<Index> u_node, u_loc, u_at;   // U nodes; their index in their island; node -> U
    std::vector<std::vector<Index>> isl_u;    // per island: its U nodes
    std::vector<WEdge> u_edge;
    std::vector<Index> u_ind, u_ind_s;        // the inductors at U nodes (held on the row?), their island
    // per u_ind: the inductance its winding's stage conductance reads, dt_f / (2·u_ind_l), on a
    // row solved with the trapezoidal companion at dt_f (apply's dt_f > 0: the variable-step
    // engine's rows, whose inductor currents are not held): L, or L(1 − k²) for a coupled
    // winding (its other winding's terminals held)
    std::vector<Real> u_ind_l;
    std::vector<std::array<Index, 2>> u_ind_e;   // per u_ind: its ends
    std::vector<Index> u_ind_iv;                 // per u_ind: its current's unknown (-1: none)
    std::vector<Index> i_comp, i_loc;         // per island: its resistor-joined component, index in it
    std::vector<std::vector<Index>> c_isl;    // per component: its islands
    std::vector<char> c_w;                    // per component: it has U nodes
    const pwl::DiodeEventState* dio = nullptr;
    std::vector<Real> w;                      // per node: its share of the island's shift
    Vector u_di;                              // per U node: the current a flipped diode adds
    bool inv_ok = true;                       // inv matches rg (false: a rebuild failed)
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
    // stage_g (with pinned): the rows are ordinary solves (apply's dt_f), so a loose node's
    // inductor is one more of its links; a loose island whose winding has no such conductance
    // (a saturable inductor, a winding in two couplings, k = 1) is refused (noted).
    bool setup(const topology::Graph& graph, const pwl::DevicePool& pool, const pwl::HistoryState& history,
               const pwl::DiodeEventState& diodes, const char* run_refusal = nullptr,
               std::vector<std::string>* notes = nullptr, bool inner = false, bool pinned = false,
               bool stage_g = false) {
        using K = pwl::DevicePool::StoredKind;
        rn.clear();
        rb.clear();
        rg.clear();
        u_node.clear();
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
        struct Bad { Index node; int why; Index branch; };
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
        // the lost common mode) keeps it by weight instead (`u_node` above), for a resistor to
        // ground or a node a source holds. Refused: a resistor into another island (that one's
        // shift moves its far end), a switch, a branch-form or Newton diode or another device
        // on a winding-only node of such an island. (The flyback's second tie, on sec_pos:
        // sec_gnd 3912 V off.)
        std::vector<char> hl(static_cast<Size>(nn) + 1, 0);   // per root: a loose node in it
        for (const Index bi : res) {
            const Index a = graph.branch(bi).from, b = graph.branch(bi).to;
            const bool la = a >= 0 && lt[static_cast<Size>(a)], lbn = b >= 0 && lt[static_cast<Size>(b)];
            if ((la || lbn) && find(a) != find(b)) {
                if (pinned && (find(a) == g0 || find(b) == g0)) {
                    hl[static_cast<Size>(find(la ? a : b))] = 1;
                    continue;
                }
                bad.push_back({a, 32, bi});
                bad.push_back({b, 32, bi});
            }
        }
        // stage_g: an island tied to ground only from its loose nodes is refused. Its shift is
        // then the tie's KCL over the loose node's weight (~1e-3 behind a diode OFF), and on the
        // flyback tied from sec_pos alone 13 of 731 ulp draws grew without bound from a Dout
        // turn-off (1.9e37 V); taking only the stored rows diverged too (1.5e235 V)
        std::vector<char> ct(static_cast<Size>(nn) + 1, 0);   // per root: a tie from a core node
        for (const Index bi : res) {
            const Index a = graph.branch(bi).from, b = graph.branch(bi).to;
            if ((find(a) == g0) == (find(b) == g0)) continue;
            const Index v = find(a) == g0 ? b : a;
            if (!lt[static_cast<Size>(v)]) ct[static_cast<Size>(find(v))] = 1;
        }
        for (const Index bi : res) {
            if (!stage_g) break;
            const Index a = graph.branch(bi).from, b = graph.branch(bi).to;
            if ((find(a) == g0) == (find(b) == g0)) continue;
            const Index v = find(a) == g0 ? b : a;
            if (lt[static_cast<Size>(v)] && hl[static_cast<Size>(find(v))] && !ct[static_cast<Size>(find(v))]) {
                bad.push_back({v, 256, bi});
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
                if (v >= 0 && lt[static_cast<Size>(v)] && hl[static_cast<Size>(find(v))] && !plain) {
                    bad.push_back({v, 32, bi});
                }
            }
        }
        // a linear winding's inductance for its stage conductance, 0: none
        auto l_eff = [&](Index bi) -> Real {
            const auto& en = history.entries();
            Size j = 0;
            while (j < en.size() && !(en[j].branch_id == bi && en[j].kind == K::Inductor)) ++j;
            if (j == en.size()) return 0;
            Real l = en[j].C_or_L;
            int n = 0;
            for (const auto& c : history.transformer_couplings()) {
                if (c.p_entry_idx != j && c.s_entry_idx != j) continue;
                const Real kc = std::clamp(c.params.k, Real{0}, Real{1});
                l *= Real{1} - kc * kc;
                ++n;
            }
            return n <= 1 && l > Real{0} && std::isfinite(l) ? l : Real{0};
        };
        for (const Index bi : lb) {
            if (!stage_g) break;
            for (const Index v : {graph.branch(bi).from, graph.branch(bi).to}) {
                if (v >= 0 && lt[static_cast<Size>(v)] && hl[static_cast<Size>(find(v))] && l_eff(bi) == Real{0}) {
                    bad.push_back({v, 128, bi});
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
        // out of the island, 64 another device (a current source), 8 a switch or diode (not noted),
        // 128 / 256 (stage_g) a winding without a stage conductance / only loose nodes tied
        std::vector<int> fl(static_cast<Size>(nn) + 1, 0);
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
        // the U nodes: an island's winding-only nodes with a resistor or diode, when it has a
        // loose node; each edge once per U end
        u_at.assign(static_cast<Size>(nn), -1);
        u_loc.clear();
        u_edge.clear();
        u_ind.clear();
        isl_u.assign(static_cast<Size>(k), {});
        dio = &diodes;
        auto u_of = [&](Index v) { return v >= 0 && v < nn ? u_at[static_cast<Size>(v)] : Index{-1}; };
        auto edge = [&](Index a, Index b, Index br, Index di) {
            for (const auto& [x, y] : {std::array<Index, 2>{a, b}, std::array<Index, 2>{b, a}}) {
                if (u_of(x) >= 0) u_edge.push_back({u_of(x), y, br, di, find(a) == find(b)});
            }
        };
        for (Index v = 0; pinned && v < nn; ++v) {
            if (!lt[static_cast<Size>(v)] || !hl[static_cast<Size>(find(v))] || sn_of(v) < 0) continue;
            u_at[static_cast<Size>(v)] = static_cast<Index>(u_node.size());
            u_loc.push_back(static_cast<Index>(isl_u[static_cast<Size>(sn_of(v))].size()));
            isl_u[static_cast<Size>(sn_of(v))].push_back(static_cast<Index>(u_node.size()));
            u_node.push_back(v);
        }
        for (const Index bi : res) edge(graph.branch(bi).from, graph.branch(bi).to, bi, -1);
        for (Size j = 0; j < diodes.entries().size(); ++j) {
            const auto& d = diodes.entries()[j];
            edge(d.from, d.to, d.branch_id, static_cast<Index>(j));
        }
        u_ind_s.clear();
        u_ind_l.clear();
        u_ind_e.clear();
        u_ind_iv.clear();
        for (const Index bi : lb) {
            const Index a = graph.branch(bi).from, b = graph.branch(bi).to;
            if (u_of(a) >= 0 || u_of(b) >= 0) {
                u_ind.push_back(bi);
                u_ind_s.push_back(sn_of(u_of(a) >= 0 ? a : b));
                u_ind_l.push_back(l_eff(bi));
                u_ind_e.push_back({a, b});
                Index iv = -1;
                for (const auto& e : history.entries()) {
                    if (e.branch_id == bi && e.kind == K::Inductor) iv = e.inductor_branch_var_id;
                }
                u_ind_iv.push_back(iv);
            }
        }
        // the components (joined by resistors) and whether they have U nodes
        i_comp.assign(static_cast<Size>(k), -1);
        i_loc.assign(static_cast<Size>(k), -1);
        c_isl.clear();
        c_w.clear();
        {
            std::vector<Index> cid(static_cast<Size>(nn) + 1, -1);
            for (Index v = 0; v < nn; ++v) {
                const Index s = sn_of(v);
                if (s < 0 || i_comp[static_cast<Size>(s)] >= 0) continue;
                Index& c = cid[static_cast<Size>(cfind(find(v)))];
                if (c < 0) {
                    c = static_cast<Index>(c_isl.size());
                    c_isl.emplace_back();
                    c_w.push_back(0);
                }
                i_comp[static_cast<Size>(s)] = c;
                i_loc[static_cast<Size>(s)] = static_cast<Index>(c_isl[static_cast<Size>(c)].size());
                c_isl[static_cast<Size>(c)].push_back(s);
            }
            for (const Index v : u_node) c_w[static_cast<Size>(i_comp[static_cast<Size>(sn_of(v))])] = 1;
        }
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
        inv_ok = inv.allFinite();
        return inv_ok;
    }

    // One note per component held to ground by resistors, with a floating capacitor, that is not
    // corrected (not one a switch or diode touches: the floating-bridge path's).
    template <class Find, class CFind, class Bad>
    static void note(const topology::Graph& graph, Find& find, CFind& cfind, const std::vector<int>& fl,
                     const std::vector<Bad>& bad, Index g0, Index odd, const char* run_refusal,
                     std::vector<std::string>& notes) {
        const Index nn = graph.num_nodes();
        auto bname = [&](Index bi) { return "'" + std::string(graph.branch_name(bi)) + "'"; };
        for (Index c = 0; c <= nn; ++c) {
            const int f = fl[static_cast<Size>(c)];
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
                     : e.why == 128 ? "inductor " + bname(e.branch) + " (saturable, k = 1 or in several couplings) "
                                     "holds a node a resistor leaves it from"
                     : e.why == 256 ? "resistor " + bname(e.branch) + " is its only kind of tie to ground, from a node "
                                     "only an inductor brings in (tie a node of its capacitors too)"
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
    // mask: the row's mode (its diodes' bits), read for the U nodes' weights; flips (== mask): a
    // plain diode the shift leaves on its forbidden side is turned in it. unheld: per u_ind,
    // 1 when the row left that inductor unpinned: its component is not shifted. A component whose
    // weights or shifts are singular is not shifted either; the others are.
    // dt_f > 0: the row was solved with the trapezoidal companion at dt_f (its inductor currents
    // free): a U node's inductor links it to its other end by dt_f / (2·u_ind_l); 0: held.
    void apply(Vector& x, const pwl::DevicePool& pool, const Vector* inj = nullptr,
               const topology::SwitchStateMask* mask = nullptr, const std::vector<char>* unheld = nullptr,
               topology::SwitchStateMask* flips = nullptr, Real dt_f = 0) {
        sum.setZero();
        const Index nn = static_cast<Index>(sn.size());
        auto sn_of = [&](Index v) { return v >= 0 && v < nn ? sn[static_cast<Size>(v)] : Index{-1}; };
        auto add = [&](Index a, Index b, Real i) {   // i leaves a, enters b
            if (sn_of(a) >= 0) sum[sn_of(a)] += i;
            if (sn_of(b) >= 0) sum[sn_of(b)] -= i;
        };
        // a hook changed a crossing resistor (refactor_parametric): its G and the inverse are
        // rebuilt from the live values (returning unshifted left a winding-only node 1.07 V off)
        bool stale = false;
        for (Size j = 0; j < rg.size(); ++j) {
            const Real g = pool.resistor_params(rb[j]).G;
            stale = stale || g != rg[j];
            rg[j] = g;
        }
        if (stale) {
            const Index k = sum.size();
            DenseMatrix lap = DenseMatrix::Zero(k, k);
            for (Size j = 0; j < rg.size(); ++j) {
                const Index sa = sn_of(rn[j][0]), sb = sn_of(rn[j][1]);
                if (sa >= 0) lap(sa, sa) += rg[j];
                if (sb >= 0) lap(sb, sb) += rg[j];
                if (sa >= 0 && sb >= 0) {
                    lap(sa, sb) -= rg[j];
                    lap(sb, sa) -= rg[j];
                }
            }
            Eigen::LDLT<DenseMatrix> f(lap);
            inv_ok = f.info() == Eigen::Success;
            if (inv_ok) inv = f.solve(DenseMatrix::Identity(k, k));
            inv_ok = inv_ok && inv.allFinite();
        }
        if (!inv_ok) return;   // (a component cut from ground, a resistor set to 0 S): no shift
        for (Size j = 0; j < rg.size(); ++j) {
            const Index a = rn[j][0], b = rn[j][1];
            add(a, b, rg[j] * (stamping::read_node_voltage(x, a) - stamping::read_node_voltage(x, b)));
        }
        for (Index v = 0; inj != nullptr && v < nn; ++v) {
            if (sn[static_cast<Size>(v)] >= 0) sum[sn[static_cast<Size>(v)]] += (*inj)[v];
        }
        alpha.noalias() = inv * sum;   // the components without U nodes (the Laplacian is block-diagonal)
        if (u_node.empty()) {
            for (Index v = 0; v < nn; ++v) {
                if (sn[static_cast<Size>(v)] >= 0) x[v] -= alpha[sn[static_cast<Size>(v)]];
            }
            return;
        }
        auto g_of = [&](const WEdge& e) {
            if (e.dio < 0) return pool.resistor_params(e.br).G;
            const auto& d = dio->entries()[static_cast<Size>(e.dio)];
            return mask != nullptr && mask->get(d.switch_idx) ? d.g_on : d.g_off;
        };
        std::vector<char> c_ok0(c_isl.size(), 1);
        for (Size i = 0; unheld != nullptr && i < u_ind.size(); ++i) {
            if ((*unheld)[i]) c_ok0[static_cast<Size>(i_comp[static_cast<Size>(u_ind_s[i])])] = 0;
        }
        std::vector<char> c_ok;
        // per island: its U nodes' KCL matrix, (Σ G at v) on the diagonal, −G to a U neighbour in
        // the island; r: Σ G to its core neighbours (w_u = 1 there). A U node with no conductance
        // keeps w = 1 (its KCL does not read its voltage). False: singular.
        auto u_system = [&](Size s, DenseMatrix& a, Vector& r) {
            const Index m = static_cast<Index>(isl_u[s].size());
            a = DenseMatrix::Zero(m, m);
            r = Vector::Zero(m);
            for (const auto& e : u_edge) {
                if (sn_of(u_node[static_cast<Size>(e.u)]) != static_cast<Index>(s)) continue;
                const Index l = u_loc[static_cast<Size>(e.u)];
                const Real g = g_of(e);
                a(l, l) += g;
                if (!e.in) continue;   // to ground or a held node: w = 0
                const Index ub = e.nb >= 0 && e.nb < nn ? u_at[static_cast<Size>(e.nb)] : Index{-1};
                if (ub >= 0) {
                    a(l, u_loc[static_cast<Size>(ub)]) -= g;
                } else {
                    r[l] += g;
                }
            }
            for (Size i = 0; dt_f > Real{0} && i < u_ind.size(); ++i) {   // both ends in the island
                if (u_ind_s[i] != static_cast<Index>(s)) continue;
                const Real g = dt_f / (Real{2} * u_ind_l[i]);   // stage_g: u_ind_l > 0
                const auto [ea, eb] = u_ind_e[i];
                for (const auto& [v, o] : {std::array<Index, 2>{ea, eb}, std::array<Index, 2>{eb, ea}}) {
                    const Index uv = v >= 0 && v < nn ? u_at[static_cast<Size>(v)] : Index{-1};
                    if (uv < 0) continue;
                    const Index l = u_loc[static_cast<Size>(uv)];
                    const Index uo = o >= 0 && o < nn ? u_at[static_cast<Size>(o)] : Index{-1};
                    a(l, l) += g;
                    if (uo >= 0) a(l, u_loc[static_cast<Size>(uo)]) -= g; else r[l] += g;
                }
            }
            for (Index l = 0; l < m; ++l) {
                if (a(l, l) == Real{0}) {
                    a.row(l).setZero();
                    a(l, l) = r[l] = 1;
                }
            }
        };
        auto wt = [&](Index v) { return v >= 0 && v < nn ? w[static_cast<Size>(v)] : Real{0}; };
        // The row's mode was decided on the round-off common mode, so the shift can leave a
        // plain diode on a U edge on its forbidden side (q read 8.5 V for 684.6 V, Dq OFF at
        // 732 V forward). Such a diode's bit is flipped in the row's mask and the U nodes are
        // first moved onto their KCL in the new mode, one exact step at α = 0 (A·d = −Δi, the
        // held inductor currents unchanged), then shifted as before; each diode flips once.
        std::vector<char> fl_done(dio != nullptr ? dio->entries().size() : 0, 0);
        for (Size pass = 0;; ++pass) {
            c_ok = c_ok0;
            for (Size s = 0; s < isl_u.size(); ++s) {
                const auto& us = isl_u[s];
                if (us.empty() || !c_ok[static_cast<Size>(i_comp[s])]) continue;
                DenseMatrix a;
                Vector r;
                u_system(s, a, r);
                Eigen::FullPivLU<DenseMatrix> f(a);
                if (!f.isInvertible()) {
                    c_ok[static_cast<Size>(i_comp[s])] = 0;
                    continue;
                }
                const Vector ws = f.solve(r);
                for (Size l = 0; l < us.size(); ++l) {
                    w[static_cast<Size>(u_node[static_cast<Size>(us[l])])] = ws[static_cast<Index>(l)];
                }
            }
            // per component with U nodes: Σ over a crossing resistor of G·(w_a·α_a − w_b·α_b) =
            // the island's sum, the other components' shifts kept (inv·sum)
            for (Size c = 0; c < c_isl.size(); ++c) {
                if (!c_w[c]) continue;
                const auto& is = c_isl[c];
                const Index m = static_cast<Index>(is.size());
                DenseMatrix lw = DenseMatrix::Zero(m, m);
                for (Size j = 0; c_ok[c] && j < rg.size(); ++j) {
                    const Index a = rn[j][0], b = rn[j][1], sa = sn_of(a), sb = sn_of(b);
                    const Index ia = sa >= 0 && i_comp[static_cast<Size>(sa)] == static_cast<Index>(c) ? i_loc[static_cast<Size>(sa)] : -1;
                    const Index ib = sb >= 0 && i_comp[static_cast<Size>(sb)] == static_cast<Index>(c) ? i_loc[static_cast<Size>(sb)] : -1;
                    if (ia >= 0) {
                        lw(ia, ia) += rg[j] * wt(a);
                        if (ib >= 0) lw(ia, ib) -= rg[j] * wt(b);
                    }
                    if (ib >= 0) {
                        lw(ib, ib) += rg[j] * wt(b);
                        if (ia >= 0) lw(ib, ia) -= rg[j] * wt(a);
                    }
                }
                Eigen::FullPivLU<DenseMatrix> f(lw);
                Vector sc(m);
                for (Index i = 0; i < m; ++i) sc[i] = sum[is[static_cast<Size>(i)]];
                const bool ok = c_ok[c] && f.isInvertible();
                const Vector ac = ok ? Vector(f.solve(sc)) : Vector::Zero(m);   // singular: this one not shifted
                for (Index i = 0; i < m; ++i) alpha[is[static_cast<Size>(i)]] = ac[i];
            }
            // flips: the row's published mask, the same object as mask (the fixed engine's cut rows)
            if (flips == nullptr || flips != mask || pass >= fl_done.size()) break;
            auto shifted = [&](Index v) {
                return v >= 0 && v < nn && sn[static_cast<Size>(v)] >= 0
                    ? x[v] - alpha[sn[static_cast<Size>(v)]] * w[static_cast<Size>(v)]
                    : stamping::read_node_voltage(x, v);
            };
            u_di.setZero(static_cast<Index>(u_node.size()));
            bool any = false;
            for (const auto& e : u_edge) {
                if (e.dio < 0 || !e.in || fl_done[static_cast<Size>(e.dio)]) continue;
                const auto& d = dio->entries()[static_cast<Size>(e.dio)];
                const Index s = sn_of(u_node[static_cast<Size>(e.u)]);
                if (s < 0 || !c_ok[static_cast<Size>(i_comp[static_cast<Size>(s)])]) continue;
                const bool on = mask->get(d.switch_idx);
                const Real va = shifted(d.from), vb = shifted(d.to);
                const Real sg = models::SwitchedDiode::crossing_signal(on, va - vb, d.params());
                // 1e-6 of the voltages: the shift moves them by the lost common mode (5.5e4 V on
                // the three-tie flyback), so events::held_tolerance's solved-state band flipped its
                // output diode there (sec_gnd 16.7 V off). shortcut: an ON diode carrying a
                // reverse current below g_on * that band is not caught (-8.6e-4 A at 1.7e-3 V)
                const Real tol = Real{1e-6} * (Real{1} + std::abs(va) + std::abs(vb));
                if (models::SwitchedDiode::decide(on, va - vb, d.params()) == on || !(std::abs(sg) > tol)) {
                    continue;
                }
                fl_done[static_cast<Size>(e.dio)] = 1;
                any = true;
                // its current change at the unshifted row (leaves the anode)
                const Real v = stamping::read_node_voltage(x, d.from) - stamping::read_node_voltage(x, d.to);
                const Real di = models::SwitchedDiode::branch_current(!on, v, d.params()) -
                                models::SwitchedDiode::branch_current(on, v, d.params());
                flips->set(d.switch_idx, !on);
                for (const auto& [n, sgn] : {std::pair<Index, Real>{d.from, Real{1}}, std::pair<Index, Real>{d.to, Real{-1}}}) {
                    const Index u = n >= 0 && n < nn ? u_at[static_cast<Size>(n)] : Index{-1};
                    if (u >= 0) u_di[u] += sgn * di;
                }
            }
            if (!any) break;
            // the U nodes onto their new-mode KCL (each island's own system), then the sums again
            for (Size s = 0; s < isl_u.size(); ++s) {
                const auto& us = isl_u[s];
                if (us.empty() || !c_ok[static_cast<Size>(i_comp[s])]) continue;
                DenseMatrix a;
                Vector r;
                u_system(s, a, r);
                Vector rhs(static_cast<Index>(us.size()));
                for (Size l = 0; l < us.size(); ++l) rhs[static_cast<Index>(l)] = -u_di[us[l]];
                Eigen::FullPivLU<DenseMatrix> f(a);
                if (!f.isInvertible()) continue;   // (c_ok set above: not reached)
                const Vector dv = f.solve(rhs);
                for (Size l = 0; l < us.size(); ++l) x[u_node[static_cast<Size>(us[l])]] += dv[static_cast<Index>(l)];
            }
            sum.setZero();
            for (Size j = 0; j < rg.size(); ++j) {
                const Index a = rn[j][0], b = rn[j][1];
                add(a, b, rg[j] * (stamping::read_node_voltage(x, a) - stamping::read_node_voltage(x, b)));
            }
            for (Index v = 0; inj != nullptr && v < nn; ++v) {
                if (sn[static_cast<Size>(v)] >= 0) sum[sn[static_cast<Size>(v)]] += (*inj)[v];
            }
            alpha.noalias() = inv * sum;
        }
        // a solved row's winding current follows its voltage's change (its companion row
        // v_a − v_b − (2L/dt)·i = hist kept): dt/(2L) times it, as the weights read it
        auto shift = [&](Index v) {
            return v >= 0 && v < nn && sn[static_cast<Size>(v)] >= 0
                       ? alpha[sn[static_cast<Size>(v)]] * w[static_cast<Size>(v)] : Real{0};
        };
        for (Size i = 0; dt_f > Real{0} && i < u_ind.size(); ++i) {
            if (u_ind_iv[i] < 0) continue;
            x[u_ind_iv[i]] -= dt_f / (Real{2} * u_ind_l[i]) * (shift(u_ind_e[i][0]) - shift(u_ind_e[i][1]));
        }
        for (Index v = 0; v < nn; ++v) {
            if (sn[static_cast<Size>(v)] >= 0) x[v] -= alpha[sn[static_cast<Size>(v)]] * w[static_cast<Size>(v)];
        }
    }
};

}  // namespace pulsim::step
