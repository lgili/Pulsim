#pragma once

// How weakly does `mask` hold its floating node groups?
//
// Nodes joined by resistors, capacitors, voltage sources and ON switches / diodes
// form groups; a group without ground is held only through its boundary: OFF
// switch / diode leaks (g_off) and inductors, whose companion conductance h/(2L)
// vanishes at a probe-sized step. A solve's KCL residual r on the group's rows comes
// back as a common-mode error r/G: a VSI star (no leak: G = 3h/(2L)) read 1e5 V at
// 4e-13 s, a switch node held by two 1e-9 S leaks ground the flyback example to a
// halt, and the phase-shift full bridge (1e-9 S leaks) grinds at rtol 3e-10.
// TR-BDF2 refines a probe-sized stage solve to rounding only under a mask whose
// weakest group leak is below kWeakHold (trbdf2_transient.hpp).
// shortcut: a chain of weak groups counts as its first link; a kind not listed
// below (transformers, controlled sources, machines, external devices) reads 0,
// i.e. always refine.

#include "pulsim/numeric/types.hpp"
#include "pulsim/pwl/device_pool.hpp"
#include "pulsim/topology/graph.hpp"

#include <algorithm>
#include <limits>
#include <vector>

namespace pulsim::step {

/// Below this leak (S) a group counts as weakly held. The inductive part of the
/// hold is not counted: at a probe-sized step it is at most span·1e-6/(2L), and a VSI
/// star's stage residual reached 1e-5 A (its backward error > 1e-9 on half its probe
/// solves), a common-mode error of 30 V even at h = 1e-9 s. Measured 2026-12-17 with
/// a leak of 1e-6 S (synchronous_flyback's switch node): 32 730 refinements moved no
/// unknown by more than 6e-9 relative; 2e-6 S (half_bridge_transformer_dc): only the
/// source current's 2C/h round-off moved. The examples' 1e-9 S leaks need it.
inline constexpr Real kWeakHold = 1e-7;

/// The smallest leak (Σ boundary g_off) of a floating group under `mask`: +inf when
/// nothing floats, 0 for a circuit holding a kind this rule does not classify.
template <class Mask>
[[nodiscard]] Real weakest_leak_hold(const topology::Graph& graph,
                                     const pwl::DevicePool& pool, const Mask& mask) {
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
    constexpr Real always = 0;
    using K = pwl::DevicePool::StoredKind;
    std::size_t sw = 0;
    for (Index b = 0; b < graph.num_branches(); ++b) {
        const auto& br = graph.branch(b);
        if (!pool.is_registered(b)) return always;
        const K kind = pool.kind_of(b);
        if (br.kind == topology::BranchKind::Switch) {
            const bool on = mask.get(sw++);
            if (kind != K::Diode && kind != K::Switch) return always;
            if (on) join(br.from, br.to);
            else weak.push_back({br.from, br.to, kind == K::Diode
                ? pool.diode_params(b).g_off : pool.switch_g_off(b)});
            continue;
        }
        switch (kind) {
        case K::Resistor:
            if (pool.resistor_params(b).G != 0) join(br.from, br.to);
            break;
        case K::Capacitor: case K::VoltageSource: case K::PWMVoltageSource:
        case K::SineVoltageSource: case K::PulseVoltageSource:
            join(br.from, br.to);
            break;
        case K::Inductor:   // h/(2L): nothing at a probe-sized step
        case K::CurrentSource: case K::SineCurrentSource: case K::PulseCurrentSource:
        case K::PwlCurrentSource:
            break;   // holds nothing
        default:
            return always;
        }
    }
    const Index gr = root(-1);
    std::vector<Real> leak(static_cast<std::size_t>(nn + 1), Real{0});
    std::vector<char> floats(static_cast<std::size_t>(nn + 1), 0);
    for (Index i = 0; i < nn; ++i)
        if (root(i) != gr) floats[static_cast<std::size_t>(root(i))] = 1;
    for (const auto& w : weak) {
        const Index ra = root(w.a), rb = root(w.b);
        if (ra == rb) continue;   // inside one group
        leak[static_cast<std::size_t>(ra)] += w.g;
        leak[static_cast<std::size_t>(rb)] += w.g;
    }
    Real g = std::numeric_limits<Real>::infinity();
    for (Index r = 0; r <= nn; ++r)
        if (floats[static_cast<std::size_t>(r)]) g = std::min(g, leak[static_cast<std::size_t>(r)]);
    return g;
}

}  // namespace pulsim::step
