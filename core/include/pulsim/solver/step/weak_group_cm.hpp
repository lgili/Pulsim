#pragma once

// The common mode of a floating capacitor group after a probe-sized solve (update-3.0-follow-ups
// wave 23). Nodes joined by capacitors, voltage sources and ON switches / diodes form blocks; a
// block without ground is held only through resistors, OFF leaks and inductors. On a probe-sized
// step a capacitor's companion 2C/h (1e10 S at 2e-14 s) carries ~2e12 A of history per row, so a
// backward-stable solve leaves eps·2e12 ~ 5e-4 A of KCL error on the block, and the block's
// common mode reads that / (its hold): ten paralleled bridges, held by 30 inductors and a 1 MΩ
// leak, stored the bus at 3-97 kV. The block's summed KCL, written over its cut branches only,
// has no capacitor term and no such round-off; it is linear in uniform block shifts α, so one
// exact Newton step (A·α = −F) puts every floating block on it. Capacitor voltages and every
// difference inside a block are untouched; a cut inductor's current moves by its own row.
// Supported: resistors, capacitors, independent voltage sources, uncoupled linear inductors,
// conductance-form diodes and switches; any other kind turns the rule off for the run.

#include "pulsim/numeric/types.hpp"
#include "pulsim/pwl/device_pool.hpp"
#include "pulsim/pwl/history_state.hpp"
#include "pulsim/sparse/matrix.hpp"
#include "pulsim/stamping/branch_coord.hpp"
#include "pulsim/topology/graph.hpp"
#include "pulsim/topology/switch_state.hpp"

#include <Eigen/Dense>

#include <array>
#include <cmath>
#include <vector>

namespace pulsim::step {

struct WeakGroupCM {
    struct Link { Index a, b; Index br; int sw; Real g_on, g_off; };   // sw < 0: a resistor
    struct Ind { Index a, b, iv; };
    struct Src { Index a, b, iv; };   // a voltage source and its branch-current unknown
    std::vector<Link> links;
    std::vector<Src> srcs;
    std::vector<std::array<Index, 2>> ties, caps;
    std::vector<Ind> inds;
    Index nn = 0;
    std::vector<Index> up, blk;   // scratch
    Eigen::MatrixXd A;
    Eigen::VectorXd F, alpha;
    Vector dx, r;                           // scratch: the shift, J·shift
    std::vector<Index> par_src, order;      // scratch: the source tree from ground

    Index find(Index v) {
        v = v >= 0 && v < nn ? v : nn;
        while (up[static_cast<Size>(v)] != v) v = up[static_cast<Size>(v)] = up[static_cast<Size>(up[static_cast<Size>(v)])];
        return v;
    }
    void join(Index a, Index b) { up[static_cast<Size>(find(a))] = find(b); }

    // Once per run: true when some capacitor can float (with every switch / diode ON).
    bool setup(const topology::Graph& graph, const pwl::DevicePool& pool, const pwl::HistoryState& history) {
        using K = pwl::DevicePool::StoredKind;
        if (!history.transformer_couplings().empty()) return false;
        nn = graph.num_nodes();
        int sw = 0;
        for (Index bi = 0; bi < graph.num_branches(); ++bi) {
            const auto& br = graph.branch(bi);
            if (!pool.is_registered(bi)) return false;
            const K k = pool.kind_of(bi);
            if (br.kind == topology::BranchKind::Switch) {
                const int s = sw++;
                if (k == K::Diode) {
                    if (pool.branch_var_id_for_switch(bi, graph) >= 0) return false;
                    const auto& p = pool.diode_params(bi);
                    links.push_back({br.from, br.to, bi, s, p.g_on, p.g_off});
                } else if (k == K::Switch) {
                    if (pool.branch_var_id_for_switch(bi, graph) >= 0) return false;
                    links.push_back({br.from, br.to, bi, s, Real{0}, pool.switch_g_off(bi)});
                } else {
                    return false;
                }
                continue;
            }
            switch (k) {
            case K::Resistor: links.push_back({br.from, br.to, bi, -1, pool.resistor_params(bi).G, Real{0}}); break;
            case K::Capacitor: caps.push_back({br.from, br.to}); ties.push_back({br.from, br.to}); break;
            case K::VoltageSource: case K::PWMVoltageSource: case K::SineVoltageSource:
            case K::PulseVoltageSource:
                ties.push_back({br.from, br.to});
                srcs.push_back({br.from, br.to, pool.branch_var_id_for_source(bi, graph)});
                break;
            case K::Inductor: {
                Index iv = -1;
                for (const auto& e : history.entries())
                    if (e.branch_id == bi && e.kind == K::Inductor) iv = e.inductor_branch_var_id;
                if (iv < 0) return false;
                inds.push_back({br.from, br.to, iv});
                break;
            }
            default: return false;
            }
        }
        up.resize(static_cast<Size>(nn) + 1);
        for (Index v = 0; v <= nn; ++v) up[static_cast<Size>(v)] = v;
        for (const auto& t : ties) join(t[0], t[1]);
        for (const auto& l : links) if (l.sw >= 0) join(l.a, l.b);
        for (const auto& c : caps) if (find(c[0]) != find(nn)) return true;
        return false;
    }

    // x: a linear solve of J under `mask`. Shifts every floating block onto its cut-branch KCL
    // when some floating block holds a capacitor. Returns the largest |α| applied (0: none).
    Real apply(Vector& x, const topology::SwitchStateMask& mask, const sparse::Matrix& J) {
        for (Index v = 0; v <= nn; ++v) up[static_cast<Size>(v)] = v;
        for (const auto& t : ties) join(t[0], t[1]);
        auto strong = [&](const Link& l) { return l.sw >= 0 && mask.get(static_cast<std::size_t>(l.sw)); };
        for (const auto& l : links) if (strong(l)) join(l.a, l.b);
        const Index g0 = find(nn);
        bool cap = false;
        for (const auto& c : caps) cap = cap || find(c[0]) != g0;
        if (!cap) return 0;
        blk.assign(static_cast<Size>(nn) + 1, -1);
        Index nb = 0;
        for (Index v = 0; v < nn; ++v) {
            const Index r = find(v);
            if (r == g0) continue;
            if (blk[static_cast<Size>(r)] < 0) blk[static_cast<Size>(r)] = nb++;
        }
        auto bk = [&](Index v) { const Index r = find(v); return r == g0 ? Index{-1} : blk[static_cast<Size>(r)]; };
        A.setZero(nb, nb);
        F.setZero(nb);
        auto vx = [&](Index v) { return stamping::read_node_voltage(x, v); };
        Real sgn = 1;   // J's node-row sign (a conductance's diagonal entry)
        for (Index v = 0; v < nn; ++v) {
            if (bk(v) >= 0) { sgn = J.coeff(v, v) < 0 ? Real{-1} : Real{1}; break; }
        }
        auto cond = [&](Index ka, Index kb, Real g, Real i) {   // i leaves ka for kb
            if (ka >= 0) { F[ka] += i; A(ka, ka) += g; }
            if (kb >= 0) { F[kb] -= i; A(kb, kb) += g; }
            if (ka >= 0 && kb >= 0) { A(ka, kb) -= g; A(kb, ka) -= g; }
        };
        for (const auto& l : links) {
            if (strong(l)) continue;
            const Index ka = bk(l.a), kb = bk(l.b);
            if (ka == kb) continue;
            const Real g = l.sw < 0 ? l.g_on : l.g_off;
            cond(ka, kb, g, g * (vx(l.a) - vx(l.b)));
        }
        for (const auto& d : inds) {
            const Index ka = bk(d.a), kb = bk(d.b);
            if (ka == kb) continue;
            // shortcut: an inductor between two floating blocks is refused (no shift): two
            // capacitor islands joined by 1 mH lost 5 mV of a 2 mF capacitor's 100 V over 4 us
            // on 10 of 61 ulp draws once shifted (cause not found); upgrade after diagnosing it.
            if (ka >= 0 && kb >= 0) return 0;
            const Real z = J.coeff(d.iv, d.iv);
            const Real ca = d.a >= 0 ? J.coeff(d.iv, d.a) : Real{0}, cb = d.b >= 0 ? J.coeff(d.iv, d.b) : Real{0};
            for (const Index v : {d.a, d.b}) {
                const Index kv = bk(v);
                if (kv < 0) continue;
                const Real s = sgn * J.coeff(v, d.iv);
                F[kv] += s * x[d.iv];
                if (z == Real{0}) continue;   // a held current: no response
                if (ka >= 0) A(kv, ka) -= s * ca / z;
                if (kb >= 0) A(kv, kb) -= s * cb / z;
            }
        }
        const Eigen::FullPivLU<Eigen::MatrixXd> lu(A);
        if (lu.rank() < nb) return 0;   // a block with no hold at all: nothing decides its shift
        alpha = lu.solve(-F);
        if (!alpha.allFinite()) return 0;
        dx.setZero(x.size());
        for (Index v = 0; v < nn; ++v) if (bk(v) >= 0) dx[v] = alpha[bk(v)];
        for (const auto& d : inds) {
            const Real z = J.coeff(d.iv, d.iv);
            if (z == Real{0}) continue;
            const Real da = bk(d.a) >= 0 ? alpha[bk(d.a)] : Real{0}, db = bk(d.b) >= 0 ? alpha[bk(d.b)] : Real{0};
            if (da == db) continue;
            const Real ca = d.a >= 0 ? J.coeff(d.iv, d.a) : Real{0}, cb = d.b >= 0 ? J.coeff(d.iv, d.b) : Real{0};
            dx[d.iv] = -(ca * da + cb * db) / z;
        }
        x += dx;
        // The cut branches' currents moved with the shift; a ground-block node whose voltage a
        // tree of voltage sources pins takes that change in those sources' currents (a 1 MΩ
        // return through a 0 V source read 83 µA off its resistor's 161 µA). Leaves first.
        if (!srcs.empty()) {
            r = J * dx;
            par_src.assign(static_cast<Size>(nn) + 1, -1);
            order.clear();
            std::vector<char> seen(static_cast<Size>(nn) + 1, 0);
            // ground first, then a root per source tree inside a floating block (a 0 V sense
            // source between n and its 1 MOhm return read 697 uA off it): the root keeps
            // its tree's residual, so it is the tree's node with the largest self-conductance,
            // the one its other branches hold (the first-listed end was the 1 MOhm return's
            // node m when the source was written m -> n: 40 uA off; the least |r| is decided
            // at round-off on femtosecond probes)
            auto grow = [&](Index root) {
                seen[static_cast<Size>(root)] = 1;
                order.push_back(root);
                for (Size q = order.size() - 1; q < order.size(); ++q) {
                    const Index u = order[q];
                    for (Index k = 0; k < static_cast<Index>(srcs.size()); ++k) {
                        const auto& sr = srcs[static_cast<Size>(k)];
                        const Index a = sr.a >= 0 ? sr.a : nn, b = sr.b >= 0 ? sr.b : nn;
                        const Index w = a == u ? b : b == u ? a : Index{-1};
                        if (w < 0 || seen[static_cast<Size>(w)] || sr.iv < 0) continue;
                        seen[static_cast<Size>(w)] = 1;
                        par_src[static_cast<Size>(w)] = k;
                        order.push_back(w);
                    }
                }
            };
            grow(nn);
            for (const auto& sr : srcs) {
                for (const Index e : {sr.a, sr.b}) {
                    if (e < 0 || sr.iv < 0 || seen[static_cast<Size>(e)]) continue;
                    const Size q0 = order.size();
                    grow(e);
                    Index best = e;
                    for (Size q = q0; q < order.size(); ++q)
                        if (std::abs(J.coeff(order[q], order[q])) > std::abs(J.coeff(best, best)))
                            best = order[q];
                    if (best == e) continue;
                    for (Size q = q0; q < order.size(); ++q) {
                        seen[static_cast<Size>(order[q])] = 0;
                        par_src[static_cast<Size>(order[q])] = -1;
                    }
                    order.resize(q0);
                    grow(best);
                }
            }
            for (Size q = order.size(); q-- > 1;) {
                const Index w = order[q];
                if (par_src[static_cast<Size>(w)] < 0) continue;   // a root
                const auto& sr = srcs[static_cast<Size>(par_src[static_cast<Size>(w)])];
                const Real jw = J.coeff(w, sr.iv);
                if (jw == Real{0}) continue;
                const Real di = -r[w] / jw;
                x[sr.iv] += di;
                const Index u = (sr.a >= 0 ? sr.a : nn) == w ? sr.b : sr.a;
                if (u >= 0) r[u] += J.coeff(u, sr.iv) * di;
            }
        }
        return nb > 0 ? alpha.cwiseAbs().maxCoeff() : Real{0};
    }
};

}  // namespace pulsim::step
