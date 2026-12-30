#pragma once

// =============================================================================
// add-branch-form-ideal-switch D4: the re-initialisation record, shared by the
// implicit engines (pwl's run_transient, run_transient_trbdf2).
// =============================================================================
//
// A mode can make states dependent (an inductor cut-set opened by ideal
// elements, a capacitor loop closed by them). Both implicit engines realise
// the charge / flux conserving projection with three SDIRK(2,2) steps; this
// header owns what they share: when a committed step entered such a mode
// impulsively, and the record of the explicit projection (DECISIONS #10):
//
//   lambda = (K x- - d) / sum(s_j^2 / M_j),   dW = lambda (K x- - d) / 2 >= 0
//
// with d = K x(t+h) (the restart leaves the constraint exact). Moved here from
// run_transient.hpp unchanged (the fixed engine's numbers are bit-identical).

#include "pulsim/numeric/dense.hpp"
#include "pulsim/pwl/branch_structure.hpp"
#include "pulsim/pwl/device_pool.hpp"
#include "pulsim/solver/result.hpp"
#include "pulsim/solver/unsupported.hpp"
#include "pulsim/stamping/branch_coord.hpp"
#include "pulsim/topology/graph.hpp"
#include "pulsim/topology/switch_state.hpp"

#include <algorithm>
#include <cmath>
#include <format>
#include <limits>
#include <string>
#include <vector>

namespace pulsim::pwl {

/// False when the state `xs` is NOT in the cut-set `d` (sum s_j i_j = 0
/// without current sources): a solve whose mask names the cut-set but whose
/// diode flip already undid it ("flip at the step's end" rule), so no
/// impulse happened. Loops: always true.
[[nodiscard]] inline bool in_dependent_mode(const topology::Graph& graph,
                                            const DevicePool& pool,
                                            const DependentStructure& d,
                                            const Vector& xs) {
    if (d.kind != DependentStructure::Kind::CutSet || !d.sources.empty()) {
        return true;
    }
    Real k = 0, scale = 0;
    for (Size j = 0; j < d.states.size(); ++j) {
        const Real i = xs[pool.branch_var_id_for_inductor(d.states[j], graph)];
        k += static_cast<Real>(d.signs[j]) * i;
        scale += std::abs(i);
    }
    return std::abs(k) <= Real{1e-9} * scale;
}

/// The impulse charge [C] KCL puts through each branch (from -> to) at a capacitor
/// loop's jump, when the capacitors' jumps take `cap_out(n)` out of node n (C·Δv,
/// from -> to). A branch can carry an impulse when it is a switch or diode ON under
/// `m`, or any kind but a resistor, inductor, capacitor or current source (a source,
/// a transformer, a Newton device). Peeled: first each such branch at a terminal
/// where it is the only one (±cap_out there), then, until nothing changes, at a node
/// where every other one is decided (a chain of switches). NaN: undecided (a cycle
/// of such branches); 0 through a branch that cannot carry one, and 0 through any
/// branch that is not a switch, diode or Newton device (a source's current integral
/// leaves the impulse out on every engine). One rule for every engine's record.
/// loop_impulsive: the branches that can carry an impulse under `m` (1) or not (0).
template <class Mask>
[[nodiscard]] std::vector<char> loop_impulsive(const topology::Graph& graph, const DevicePool& pool,
                                               const Mask& m) {
    using SK = DevicePool::StoredKind;
    const auto nb = static_cast<Size>(graph.num_branches());
    std::vector<char> imp(nb, char{1});
    Size k = 0;
    for (Index b = 0; b < graph.num_branches(); ++b) {
        const bool sw = graph.branch(b).kind == topology::BranchKind::Switch;
        const Size ks = sw ? k++ : Size{0};
        if (!pool.is_registered(b)) continue;
        switch (pool.kind_of(b)) {
        case SK::Switch: case SK::Diode:
            if (sw) imp[static_cast<Size>(b)] = ks < m.size() && m.get(ks) ? char{1} : char{0};
            break;
        case SK::Resistor: case SK::Inductor: case SK::SaturableInductor:
        case SK::Capacitor: case SK::NonlinearCapacitor: case SK::CurrentSource:
        case SK::SineCurrentSource: case SK::PulseCurrentSource: case SK::PwlCurrentSource:
            imp[static_cast<Size>(b)] = char{0};
            break;
        default: break;
        }
    }
    return imp;
}

/// The charges themselves (the rule above).
template <class Mask, class CapOut>
[[nodiscard]] std::vector<Real> loop_charges(const topology::Graph& graph, const DevicePool& pool,
                                             const Mask& m, CapOut&& cap_out) {
    const auto nb = static_cast<Size>(graph.num_branches());
    const auto imp = loop_impulsive(graph, pool, m);
    std::vector<std::vector<Index>> at(static_cast<Size>(graph.num_nodes()));
    for (Index b = 0; b < graph.num_branches(); ++b) {
        const auto& br = graph.branch(b);
        if (!imp[static_cast<Size>(b)] || br.from == br.to) continue;
        for (const Index n : {br.from, br.to})
            if (stamping::node_is_active(n) && n < graph.num_nodes()) at[static_cast<Size>(n)].push_back(b);
    }
    std::vector<Real> q(nb, Real{0});   // a branch that cannot carry one: none
    std::vector<char> known(nb, char{0});
    for (Size b = 0; b < nb; ++b)
        if (imp[b]) q[b] = std::numeric_limits<Real>::quiet_NaN();
    // pass 0: alone at a terminal (the earlier rule, bit for bit); then the peel
    for (bool first = true, changed = true; changed; first = false) {
        changed = first;
        for (Index b = 0; b < graph.num_branches(); ++b) {
            if (!imp[static_cast<Size>(b)] || known[static_cast<Size>(b)]) continue;
            const auto& br = graph.branch(b);
            if (br.from == br.to) continue;
            for (const Index n : {br.from, br.to}) {
                if (!stamping::node_is_active(n) || n >= graph.num_nodes()) continue;
                Real r = 0;
                bool ok = true;
                for (const Index c : at[static_cast<Size>(n)]) {
                    if (c == b) continue;
                    if (first || !known[static_cast<Size>(c)]) { ok = false; break; }
                    r += graph.branch(c).from == n ? q[static_cast<Size>(c)] : -q[static_cast<Size>(c)];
                }
                if (!ok) continue;
                const Real s = first ? cap_out(n) : r + cap_out(n);
                q[static_cast<Size>(b)] = n == br.from ? -s : s;
                known[static_cast<Size>(b)] = 1;
                changed = changed || !first;
                break;
            }
        }
    }
    // a switch / diode / Newton device and a voltage source (impulse 3.1: it delivers C·Δv in
    // zero time) book their charge; shortcut: a transformer winding keeps the regular part
    // only, until its windings are listed on every engine's record
    for (Index b = 0; b < graph.num_branches(); ++b) {
        const auto kind = graph.branch(b).kind;
        if (kind != topology::BranchKind::Switch && kind != topology::BranchKind::Nonlinear &&
            !pool.is_voltage_source(b))
            q[static_cast<Size>(b)] = 0;
    }
    return q;
}

/// Lists on *first each voltage source the charges `q` (loop_charges) put an impulse
/// through and that no record of [first, last) lists yet, with that charge. Records whose
/// charges are not filled one per device are left alone.
template <class It>
void list_source_charges(It first, It last, const topology::Graph& graph, const DevicePool& pool,
                         const std::vector<Real>& q) {
    if (first == last || first->charges.size() != first->devices.size()) return;
    for (Index b = 0; b < graph.num_branches(); ++b) {
        const Real c = q[static_cast<Size>(b)];
        if (!pool.is_voltage_source(b) || c == Real{0}) continue;   // NaN: listed, undecided
        const std::string nm(graph.branch_name(b));
        bool listed = false;
        for (auto r = first; r != last && !listed; ++r)
            listed = std::find(r->devices.begin(), r->devices.end(), nm) != r->devices.end();
        if (listed) continue;
        first->devices.push_back(nm);
        first->charges.push_back(c);
    }
}

/// A capacitor loop that closes through no switching device (a source onto a capacitor
/// divider at the start, an ON switch beside it feeding a load): a listed switch / diode
/// that KCL (`q`, loop_charges) gives exactly no charge is a bystander at a capacitor
/// terminal when the voltage sources' charges alone balance every node's capacitor jump
/// (`cap_out`, within the 5 % of list_loop_shares). Such devices are taken off the record:
/// the energy is no device's (dsed / trbdf2 name the source only; a half bridge on a split
/// link booked the link's 4 J to S1). true: some were removed. A device that is in the
/// loop behind a series resistor also reads 0, but then a capacitor node does not balance.
template <class CapOut>
bool drop_loop_bystanders(solver::ReinitRecord& rec, const topology::Graph& graph,
                          const DevicePool& pool, CapOut&& cap_out) {
    if (rec.kind != "capacitor_loop" || rec.devices.empty() ||
        rec.charges.size() != rec.devices.size())
        return false;
    // a source's charge as the record lists it (list_source_charges; KCL alone leaves
    // it undecided at a node it shares with a switch: the half bridge's rail); NaN: none
    const auto listed = [&](Index b) {
        for (Size k = 0; k < rec.devices.size(); ++k)
            if (graph.branch_name(b) == rec.devices[k]) return rec.charges[k];
        return std::numeric_limits<Real>::quiet_NaN();
    };
    // the scale is the record's largest source charge: a divider's mid node nets two
    // capacitor charges to round-off, not to zero (the half bridge's split link)
    Real mag = Real{0};
    for (Size k = 0; k < rec.charges.size(); ++k) mag = std::max(mag, std::abs(rec.charges[k]));
    for (Index n = 0; n < graph.num_nodes(); ++n) {
        if (!stamping::node_is_active(n)) continue;
        Real s = cap_out(n);
        for (Index b = 0; b < graph.num_branches(); ++b) {
            const auto& br = graph.branch(b);
            if (!pool.is_voltage_source(b) || br.from == br.to || (br.from != n && br.to != n)) continue;
            const Real c = listed(b);
            s += br.from == n ? c : -c;
        }
        if (!(std::abs(s) <= Real{0.05} * mag)) return false;   // NaN: undecided
    }
    std::vector<std::string> dev;
    std::vector<Real> chg;
    bool source = false;
    for (Size k = 0; k < rec.devices.size(); ++k) {
        bool vs = false;
        for (Index b = 0; b < graph.num_branches() && !vs; ++b)
            vs = pool.is_voltage_source(b) && graph.branch_name(b) == rec.devices[k];
        if (!vs && rec.charges[k] != Real{0}) return false;   // a device carries one (or NaN)
        if (!vs) continue;
        source = source || rec.charges[k] != Real{0};
        dev.push_back(rec.devices[k]);
        chg.push_back(rec.charges[k]);
    }
    if (!source || dev.size() == rec.devices.size()) return false;
    rec.devices = std::move(dev);
    rec.charges = std::move(chg);
    return true;
}

/// A capacitor loop's dissipation split (pwl): every switch / diode carrying a charge in
/// `q` (loop_charges) is named on `rec` (devices / charges where missing) and in
/// `energy_devices`. When they all carry the same charge (one series path: one current
/// through all, so E_k = R_k·∫i²) and each has a constant resistance, `energies` holds
/// dW·R_k / ΣR (capacitor bank 10 µs, S 10 mΩ + D 1 mΩ: dsed 0.22866 / 0.022866 J).
/// A resistor in series on that path (a node where it meets only one other resistor,
/// switch or diode conducting under `m`) carries the same charge, which loop_charges
/// leaves out: it is carried through such nodes here, so the resistor and the devices
/// beyond it are named and share too (S 10 mΩ + Rx 5 mΩ + D 1 mΩ: dsed 0.1569 / 0.0785 /
/// 0.0157 J). Otherwise (parallel paths, an undecided NaN charge, a Newton device, no
/// resistance in the loop, a diode with a forward drop V_f, a path that does not close:
/// a node without a capacitor where the named charges do not balance) `energies` stays
/// empty: the share is not derived and dW stays with the cause (dsed's inexact-split
/// convention). A resistor in a capacitor's return leg (capacitor -> Rx -> ground, an
/// ESR: the node holds capacitors, that one resistor and nothing else that can carry a
/// charge) takes the capacitors' jump there (`cap_out`, loop_charges' own) and is carried
/// on like the others (C2's return 5 mOhm: dsed S 0.15695 / D 0.01570 / Rx 0.07843 J; it
/// was left out and its energy shared by S and D). A capacitor terminal whose jump no
/// named element carries (two resistors in the return) leaves the path open: not booked.
/// shortcut: the series pass starts from a device loop_charges gave a
/// charge; S wired from its capacitor-less node gets 0 there and the loop stays unbooked.
template <class Mask, class CapOut>
void list_loop_shares(solver::ReinitRecord& rec, const topology::Graph& graph,
                      const DevicePool& pool, const std::vector<Real>& q_in, const Mask& m,
                      CapOut&& cap_out) {
    if (rec.kind != "capacitor_loop" || rec.charges.size() != rec.devices.size()) return;
    rec.energy_devices.clear();
    rec.energies.clear();
    using SK = DevicePool::StoredKind;
    const auto resistor = [&](Index b) { return pool.is_registered(b) && pool.kind_of(b) == SK::Resistor; };
    std::vector<Real> q = q_in;
    bool closed = true;
    // a device's resistance to the transfer: NaN when its share has no closed form (a forward
    // drop, a Newton law); an inductor in series carries the loop's current and dissipates
    // nothing (1 nH in the loop left all 0.25 J with the switch: dsed S 0.192 J)
    const auto r_of = [&](Index b) -> Real {
        if (resistor(b)) return Real{1} / pool.resistor_params(b).G;
        if (!pool.is_registered(b)) return std::numeric_limits<Real>::quiet_NaN();
        const auto kd = pool.kind_of(b);
        const bool diode = kd == SK::Diode;
        const bool drop = diode && pool.diode_params(b).V_f != Real{0};
        if (kd == SK::Inductor) return Real{0};
        if (pool.is_branch_form(b) && !drop) return pool.branch_R_on(b);
        if (kd == SK::Switch) return Real{1} / pool.switch_g_on(b);
        if (diode && !drop) return Real{1} / pool.diode_params(b).g_on;
        return std::numeric_limits<Real>::quiet_NaN();
    };
    const auto imp = loop_impulsive(graph, pool, m);
    const auto chain = [&](Index b) {
        return resistor(b) || imp[static_cast<Size>(b)] != 0 ||
               (pool.is_registered(b) && pool.kind_of(b) == SK::Inductor);
    };
    // conducting resistive elements between the same two nodes act as one: KCL alone leaves
    // their charges undecided (a cycle), and all of dW stayed with the cause (two resistors
    // in parallel: S 0.250 J for dsed's 0.203 J). rep[b]: the group's first branch; the
    // group shares as 1 / sum(G), its members by their conductance.
    const Index nbr = graph.num_branches();
    std::vector<Index> rep(static_cast<Size>(nbr));
    std::iota(rep.begin(), rep.end(), Index{0});
    std::vector<Real> gsum(static_cast<Size>(nbr), Real{0});
    for (Index b = 0; b < nbr; ++b) {
        const auto& bb = graph.branch(b);
        const Real rb = r_of(b);
        if (rep[static_cast<Size>(b)] != b || bb.from == bb.to || !chain(b) || !(rb > Real{0}) ||
            !std::isfinite(rb) || pool.is_voltage_source(b))
            continue;
        for (Index c = b + 1; c < nbr; ++c) {
            const auto& cb = graph.branch(c);
            const Real rc = r_of(c);
            const bool same = (cb.from == bb.from && cb.to == bb.to) || (cb.from == bb.to && cb.to == bb.from);
            if (!same || !chain(c) || !(rc > Real{0}) || !std::isfinite(rc) || pool.is_voltage_source(c)) continue;
            if (gsum[static_cast<Size>(b)] == Real{0}) gsum[static_cast<Size>(b)] = Real{1} / rb;
            gsum[static_cast<Size>(b)] += Real{1} / rc;
            rep[static_cast<Size>(c)] = b;
            q[static_cast<Size>(c)] = Real{0};
        }
        if (gsum[static_cast<Size>(b)] != Real{0}) q[static_cast<Size>(b)] = Real{0};   // found by the walk
    }
    {   // the series chain through two-branch nodes (no capacitor there: it would be a third)
        const Index nn = graph.num_nodes();
        std::vector<std::vector<Index>> at(static_cast<Size>(nn));
        for (Index b = 0; b < graph.num_branches(); ++b) {
            const auto& br = graph.branch(b);
            if (br.from == br.to || rep[static_cast<Size>(b)] != b) continue;
            for (const Index n : {br.from, br.to})
                if (stamping::node_is_active(n) && n < nn) at[static_cast<Size>(n)].push_back(b);
        }
        std::vector<Real> co(static_cast<Size>(nn), Real{0});   // the capacitors' jump out of each node
        Real qref = 0;
        for (Index n = 0; n < nn; ++n) {
            if (!stamping::node_is_active(n)) continue;
            co[static_cast<Size>(n)] = cap_out(n);
            qref = std::max(qref, std::abs(co[static_cast<Size>(n)]));
        }
        // true: a branch at n that can carry a charge other than `skip` (kInvalidIndex: any
        // with a nonzero one; else any at all that is not a capacitor / inductor / open)
        const auto carried = [&](Index n, Index skip) {
            for (const Index b : at[static_cast<Size>(n)]) {
                if (b == skip) continue;
                if (skip == kInvalidIndex ? q[static_cast<Size>(b)] != Real{0} : chain(b)) return true;
            }
            return false;
        };
        for (bool changed = true; changed;) {
            changed = false;
            for (Index n = 0; n < nn; ++n) {   // a capacitor's return leg: its one resistor
                const Real s = co[static_cast<Size>(n)];
                if (!(std::abs(s) > Real{0.05} * qref)) continue;
                Index r = kInvalidIndex;
                for (const Index b : at[static_cast<Size>(n)])
                    if (resistor(b)) r = r == kInvalidIndex ? b : graph.num_branches();
                if (r == kInvalidIndex || r == graph.num_branches() ||
                    q[static_cast<Size>(r)] != Real{0} || carried(n, r))
                    continue;
                q[static_cast<Size>(r)] = graph.branch(r).from == n ? -s : s;
                changed = true;
            }
            for (Index n = 0; n < nn; ++n) {
                const auto& a = at[static_cast<Size>(n)];
                if (a.size() != 2 || !chain(a[0]) || !chain(a[1])) continue;
                for (int s = 0; s < 2; ++s) {
                    const Index b1 = a[static_cast<Size>(s)], b2 = a[static_cast<Size>(1 - s)];
                    const Real c1 = q[static_cast<Size>(b1)];
                    if (!std::isfinite(c1) || c1 == Real{0} || q[static_cast<Size>(b2)] != Real{0}) continue;
                    const Real out = graph.branch(b1).from == n ? c1 : -c1;   // b1's charge out of n
                    q[static_cast<Size>(b2)] = graph.branch(b2).from == n ? -out : out;
                    changed = true;
                }
            }
        }
        // the path must close: at a node without a capacitor the charges in and out balance
        // (a device past a branch point the pass cannot reach left S and Rx sharing all dW,
        // D nothing: S 0.1653 J for dsed's 0.157); open: named, not booked
        for (Index n = 0; n < nn && closed; ++n) {
            Real sum = 0, mag = 0;
            bool cap = false;
            for (const Index b : at[static_cast<Size>(n)]) {
                if (pool.is_registered(b)) {
                    const auto kd = pool.kind_of(b);
                    cap = cap || kd == SK::Capacitor || kd == SK::NonlinearCapacitor;
                }
                const Real c = q[static_cast<Size>(b)];
                if (!std::isfinite(c) || c == Real{0}) continue;
                sum += graph.branch(b).from == n ? c : -c;
                mag = std::max(mag, std::abs(c));
            }
            closed = cap || !(std::abs(sum) > Real{0.05} * mag);
            // a capacitor terminal whose jump nothing named carries: the path is not found
            if (cap && std::abs(co[static_cast<Size>(n)]) > Real{0.05} * qref && !carried(n, kInvalidIndex))
                closed = false;
        }
    }
    std::vector<Index> bs;
    std::vector<Real> rs;
    bool ok = closed;
    Real q0 = 0, rsum = 0;
    for (Index b = 0; b < graph.num_branches(); ++b) {
        const Real c = q[static_cast<Size>(b)];
        if (c == Real{0} || pool.is_voltage_source(b)) continue;   // NaN: listed, undecided
        const Real r = !std::isfinite(c) ? std::numeric_limits<Real>::quiet_NaN()
                     : gsum[static_cast<Size>(b)] != Real{0} ? Real{1} / gsum[static_cast<Size>(b)] : r_of(b);
        if (q0 == Real{0}) q0 = std::abs(c);
        // parallel paths are a cycle (NaN); a branch point splits the charge. shortcut: 5 %
        // admits the step's slow motion at the two ends (0.5 % on the bank at dt 10 µs: Rc
        // charges C1, R2 drains C2), and a branch under 5 % is shared as series
        ok = ok && r >= Real{0} && std::abs(std::abs(c) - q0) <= Real{0.05} * q0;
        bs.push_back(b);
        rs.push_back(r);
        rsum += r;
    }
    ok = ok && rsum > Real{0} && std::isfinite(rsum);
    // A capacitor directly across a voltage source is charged by the source alone, in no
    // time and through no device: that part of dW is the source's (dsed and trbdf2 record
    // it on the source). It was booked to the switch closing beside it in the same record
    // (10 V, 1 uF across the source and 1 uF behind the switch: S 1.0e-4 J for 5.0e-5 J).
    // shortcut: only capacitors on the source's own two nodes, and only when no other
    // capacitor shares those nodes (the node's jump is then theirs alone); a capacitor
    // behind a second source in series is left to the devices as before.
    Real dw_src = 0;
    std::string src;
    using SKc = DevicePool::StoredKind;
    const auto cap = [&](Index c) { return pool.is_registered(c) && pool.kind_of(c) == SKc::Capacitor; };
    for (Index b = 0; b < graph.num_branches(); ++b) {
        const auto& sb = graph.branch(b);
        if (!pool.is_voltage_source(b) || sb.from == sb.to) continue;
        Real ctot = 0;
        bool only = true;
        for (Index c = 0; c < graph.num_branches() && only; ++c) {
            const auto& cb = graph.branch(c);
            const bool pc = pool.is_registered(c) &&
                            (pool.kind_of(c) == SKc::Capacitor || pool.kind_of(c) == SKc::NonlinearCapacitor);
            if (!pc || cb.from == cb.to) continue;
            const bool across = (cb.from == sb.from && cb.to == sb.to) || (cb.from == sb.to && cb.to == sb.from);
            const bool touches = cb.from == sb.from || cb.to == sb.from || cb.from == sb.to || cb.to == sb.to;
            const bool at_active = (stamping::node_is_active(sb.from) && (cb.from == sb.from || cb.to == sb.from)) ||
                                   (stamping::node_is_active(sb.to) && (cb.from == sb.to || cb.to == sb.to));
            if (across && cap(c)) ctot += pool.capacitor_params(c).C;
            else if (touches && at_active) only = false;
        }
        if (!only || !(ctot > Real{0})) continue;
        const Real qs = stamping::node_is_active(sb.from) ? cap_out(sb.from) : cap_out(sb.to);
        if (!std::isfinite(qs) || qs == Real{0}) continue;
        dw_src += Real{0.5} * qs * qs / ctot;
        if (src.empty()) src = std::string(graph.branch_name(b));
    }
    dw_src = std::min(dw_src, rec.dW);
    // one device alone on a closed path takes all of it, whatever its law (an ideal R_on = 0
    // switch, a diode with a drop): `energies` empty then always means "several devices, the
    // split not derived", which the loss summary tells (it books dW to the cause)
    const bool lone = !ok && closed && bs.size() == 1;
    // (the source's part is taken off only where the rest is split: an unsplit loop keeps the
    // whole conserved dW with the cause, told by the summary's warning)
    const Real dw_dev = ok || lone ? rec.dW - dw_src : rec.dW;
    const auto put = [&](Index b, Real charge, Real energy) {
        const std::string nm(graph.branch_name(b));
        if (std::find(rec.devices.begin(), rec.devices.end(), nm) == rec.devices.end()) {
            rec.devices.push_back(nm);
            rec.charges.push_back(charge);
        }
        rec.energy_devices.push_back(nm);
        if (ok || lone) rec.energies.push_back(energy);
    };
    for (Size k = 0; k < bs.size(); ++k) {
        const Index b = bs[k];
        const Real qb = q[static_cast<Size>(b)];
        const Real e = lone ? dw_dev : ok ? dw_dev * rs[k] / rsum : Real{0};
        const Real g = gsum[static_cast<Size>(b)];
        // a split loop does not name its inductor: it dissipates nothing (a 0 J booking to a
        // device without a loss row would be reported as lost)
        if ((ok || lone) && pool.is_registered(b) && pool.kind_of(b) == SK::Inductor) continue;
        if (g == Real{0}) { put(b, qb, e); continue; }
        for (Index c = b; c < nbr; ++c) {   // a parallel group: by conductance
            if (rep[static_cast<Size>(c)] != b) continue;
            const Real w = Real{1} / (r_of(c) * g);
            const bool same = graph.branch(c).from == graph.branch(b).from;
            put(c, (same ? qb : -qb) * w, e * w);
        }
    }
    if ((ok || lone) && dw_src > Real{1e-6} * rec.dW && dw_src > Real{0}) {
        rec.energy_devices.push_back(src);
        rec.energies.push_back(dw_src);
    }
}

/// An inductor cut's impulse volt-seconds at every node, into `rec.area_nodes` /
/// `rec.areas` (nodes holding none are left out; NaN: not decided). Over the instant
/// every branch with a finite current holds no area -- a resistor, a capacitor, an
/// independent voltage source, a switch / diode conducting under `m` -- and an
/// inductor holds its flux jump `dflux(b)` (V·s, from -> to, mutual terms included;
/// NaN: unknown). What is open under `m` (an OFF switch or diode, whose voltage
/// carries the impulse), a current source, a controlled source or a Newton device
/// decides nothing. Walked from ground (0 V·s). One rule for every engine's record.
template <class Mask, class DFlux, class Rec>
void set_node_areas(Rec& rec, const topology::Graph& graph, const DevicePool& pool, const Mask& m,
                    DFlux&& dflux) {
    using SK = DevicePool::StoredKind;
    const Index nn = graph.num_nodes();
    const auto id = [&](Index n) { return stamping::node_is_active(n) && n < nn ? n : nn; };   // nn: ground
    std::vector<std::vector<std::pair<Index, Real>>> adj(static_cast<Size>(nn) + 1);
    Size k = 0;
    for (Index b = 0; b < graph.num_branches(); ++b) {
        const auto& br = graph.branch(b);
        const bool sw = br.kind == topology::BranchKind::Switch;
        const Size ks = sw ? k++ : Size{0};
        if (!pool.is_registered(b) || id(br.from) == id(br.to)) continue;
        Real w = 0;
        switch (pool.kind_of(b)) {
        case SK::Switch: case SK::Diode:
            if (!(sw && ks < m.size() && m.get(ks))) continue;
            break;
        case SK::Resistor: case SK::Capacitor: case SK::NonlinearCapacitor: case SK::VoltageSource:
        case SK::PWMVoltageSource: case SK::SineVoltageSource: case SK::PulseVoltageSource:
            break;
        case SK::Inductor: case SK::SaturableInductor:
            w = dflux(b);
            if (!std::isfinite(w)) continue;
            break;
        default: continue;
        }
        adj[static_cast<Size>(id(br.from))].emplace_back(id(br.to), w);    // a(from) - a(to) = w
        adj[static_cast<Size>(id(br.to))].emplace_back(id(br.from), -w);
    }
    std::vector<Real> a(static_cast<Size>(nn) + 1, std::numeric_limits<Real>::quiet_NaN());
    a[static_cast<Size>(nn)] = 0;
    for (std::vector<Index> q{nn}; !q.empty();) {
        const Index u = q.back();
        q.pop_back();
        for (const auto& [v, w] : adj[static_cast<Size>(u)])
            if (std::isnan(a[static_cast<Size>(v)])) {
                a[static_cast<Size>(v)] = a[static_cast<Size>(u)] - w;
                q.push_back(v);
            }
    }
    for (Index n = 0; n < nn; ++n)
        if (a[static_cast<Size>(n)] != Real{0}) {
            rec.area_nodes.push_back(graph.node(n).name);
            rec.areas.push_back(a[static_cast<Size>(n)]);
        }
}

/// The last committed mode and the D4 records made against it.
class ReinitTracker {
public:
    ReinitTracker(const topology::Graph& graph, const DevicePool& pool,
                  bool active)
        : graph_{graph}, pool_{pool} {
        if (!active) return;
        long s = 0;
        for (Index b = 0; b < graph.num_branches(); ++b) {
            const bool sw = graph.branch(b).kind == topology::BranchKind::Switch;
            slot_.push_back(sw ? s++ : -1L);
        }
    }

    /// True when a gated (non-diode) switch bit differs between the last
    /// committed mode and `now`.
    [[nodiscard]] bool gated_change(const topology::SwitchStateMask& now) const {
        bool gated = false;
        if (!known_) return gated;
        for (Index el = 0; el < graph_.num_branches(); ++el) {
            const long s = slot_[static_cast<std::size_t>(el)];
            if (s < 0 || !pool_.is_registered(el) ||
                pool_.kind_of(el) == DevicePool::StoredKind::Diode) {
                continue;
            }
            gated = gated ||
                now.get(static_cast<Size>(s)) != prev_.get(static_cast<Size>(s));
        }
        return gated;
    }

    /// Dependent structures of the mode `now` that the last committed mode
    /// did not have, entered by a gated change anywhere (a gate can force a
    /// diode into the mode: charge pump, review M3) or at the start. A diode
    /// commutating on its own is consistent (it crossed its threshold); with
    /// `gated_only = false` those entries are returned too.
    [[nodiscard]] std::vector<const DependentStructure*>
    entering(BranchStructureChecker& structure, const topology::SwitchStateMask& now,
             bool gated_only = true) {
        std::vector<const DependentStructure*> out;
        const auto& ms = structure.check(now, true);
        const bool gated_step = gated_change(now);
        const ModeStructure* before = known_ ? &structure.check(prev_, true) : nullptr;
        for (const auto& d : ms.dependent) {
            bool old = false;
            if (before != nullptr) {
                for (const auto& o : before->dependent) {
                    old = old || (o.kind == d.kind && o.states == d.states &&
                                  o.elements == d.elements);
                }
            }
            if (old || (gated_only && !(gated_step || !known_))) continue;
            out.push_back(&d);
        }
        return out;
    }

    /// After a committed step solved under `stamped` from `x_prev` (at
    /// `t_prev`) to `x`: record each dependent structure the step entered
    /// impulsively (the explicit projection), or raise on 'error'.
    /// `x_prev` / `t_prev`: the state and time the mode was entered from (the
    /// fixed engine's event split passes the split instant's left limit).
    /// `gated_only = false` (trbdf2's diode landing): diode entries too, and the
    /// last committed mode is kept (no step was committed under `stamped`).
    void record(BranchStructureChecker& structure,
                const topology::SwitchStateMask& stamped, const Vector& x_prev,
                const Vector& x, Real t_prev, long sample, bool on_impulse_error,
                const char* engine, solver::SimulationResult& result,
                bool gated_only = true, bool charges = false, Real h = 0) {
        const auto ent = entering(structure, stamped, gated_only);
        const auto& deps = structure.check(stamped, true).dependent;
        std::vector<char> grouped(deps.size(), 0);
        for (const DependentStructure* dp : ent) {
            const auto& d = *dp;
            // shortcut: a natural diode commutation in the same step as an
            // unrelated gate edge records its small residual too; upgrade
            // by locating the crossing.
            if (!in_dependent_mode(graph_, pool_, d, x)) continue;
            const bool cut = d.kind == DependentStructure::Kind::CutSet;
            // Structures of the mode that share a state with d constrain its
            // projection too (an ideal clamp diode across C2 when S closes
            // C1 -S- C2: C2 is held, C1 dumps all of its charge — 50 nJ, not
            // the free share's 2.381 nJ): one joint record for the group.
            const auto di = static_cast<Size>(dp - deps.data());
            if (di < deps.size() && grouped[di]) continue;
            std::vector<Size> grp;
            if (di < deps.size()) {
                grp.push_back(di);
                grouped[di] = 1;
                for (Size q = 0; q < grp.size(); ++q) {
                    for (Size o = 0; o < deps.size(); ++o) {
                        if (grouped[o] || deps[o].kind != d.kind) continue;
                        bool shares = false;
                        for (const Index st : deps[grp[q]].states) {
                            shares = shares || std::find(deps[o].states.begin(), deps[o].states.end(),
                                                         st) != deps[o].states.end();
                        }
                        if (shares) {
                            grouped[o] = 1;
                            grp.push_back(o);
                        }
                    }
                }
            }
            if (grp.size() > 1) {
                record_group_(deps, grp, d, cut, stamped, x_prev, x, t_prev, sample,
                              on_impulse_error, engine, result, charges, h);
                continue;
            }
            std::vector<Real> xa, xb, mm;
            Real kx0 = 0, kx1 = 0, inv_m = 0, scale = 0, noise = 0;
            for (Size j = 0; j < d.states.size(); ++j) {
                const Index b = d.states[j];
                noise += round_off_(b, cut, x_prev, x, h);
                Real a = 0, c = 0, m = 0;
                if (cut) {
                    const Index v = pool_.branch_var_id_for_inductor(b, graph_);
                    a = x_prev[v];
                    c = x[v];
                    m = pool_.inductor_params(b).L;
                } else {
                    const auto& br = graph_.branch(b);
                    a = stamping::read_node_voltage(x_prev, br.from) -
                        stamping::read_node_voltage(x_prev, br.to);
                    c = stamping::read_node_voltage(x, br.from) -
                        stamping::read_node_voltage(x, br.to);
                    m = pool_.capacitor_params(b).C;
                }
                xa.push_back(a);
                xb.push_back(c);
                mm.push_back(m);
                scale += std::abs(a) + std::abs(c);
                kx0 += static_cast<Real>(d.signs[j]) * a;
                kx1 += static_cast<Real>(d.signs[j]) * c;
                inv_m += Real{1} / m;
            }
            // d = K x(t+h): the restart leaves the constraint exact.
            const Real r = kx0 - kx1;
            // Already consistent (start, resume, equal capacitors):
            // round-off is not an impulse (review M1).
            if (std::abs(r) <= Real{1e-12} * scale + noise) continue;
            solver::ReinitRecord rec;
            rec.t = t_prev;
            rec.kind = cut ? "cut_set" : "capacitor_loop";
            for (const Index el : d.elements) {
                rec.devices.emplace_back(graph_.branch_name(el));
            }
            for (const Index b : d.states) {
                rec.states.emplace_back(graph_.branch_name(b));
            }
            rec.lambda = r / inv_m;
            rec.dW = Real{0.5} * rec.lambda * r;
            for (Size j = 0; j < xa.size(); ++j) {
                const Real proj = xa[j] -
                    static_cast<Real>(d.signs[j]) * rec.lambda / mm[j];
                rec.projection_gap = std::max(rec.projection_gap,
                                              std::abs(proj - xb[j]));
            }
            rec.sample = sample;
            rec.cause = cause_(d, stamped);
            if (charges && !cut) {
                std::vector<Real> dq;   // C·Δv of each state: -sign·λ
                for (Size j = 0; j < d.states.size(); ++j)
                    dq.push_back(-static_cast<Real>(d.signs[j]) * rec.lambda);
                charges_(rec, d.elements, d.states, dq, stamped, std::string_view{engine} == "pwl");
            }
            if (on_impulse_error) {
                std::string sts;
                for (const auto& s : rec.states) {
                    sts += (sts.empty() ? "" : ", ") + s;
                }
                throw UnsupportedError(
                    engine, "impulse", rec.devices.front(),
                    std::string(stored_kind_name(pool_.kind_of(d.elements.front()))),
                    std::format(
                        "on_impulse='error': at t = {} '{}' makes {} "
                        "dependent ({}); re-initialising them moves "
                        "{:.6g} {} and removes {:.6g} J.",
                        t_prev, rec.devices.front(), sts,
                        cut ? "an inductor cut-set" : "a capacitor loop",
                        rec.lambda, cut ? "V*s" : "C", rec.dW));
            }
            result.reinit_records.push_back(std::move(rec));
        }
        if (!gated_only) return;
        prev_ = stamped;
        known_ = true;
    }

    /// A committed state whose step entered no new dependent structure
    /// (an event landing, a committed probe): the mode is remembered only.
    void note(const topology::SwitchStateMask& m) {
        prev_ = m;
        known_ = true;
    }

private:
    /// The solve's own round-off on state `b` of a loop, in its own units, over a step `h`:
    /// 16 ulp of the larger of what it is read from and what moved it. A capacitor: the
    /// |v| of its nodes and (h/C)·|i| of the branch currents at its non-ground nodes (the
    /// clamp's t = 0 step: a loop at 0 V read 2.4e-23 V from the diode's 1.9e-4 A). An
    /// inductor of a cut: |i| of its branch and (h/L)·|v| of its nodes. Only this loop's
    /// quantities: the whole state's largest entry (a 1 kV source's 1e9 A closing beside
    /// it, read as volts) dropped a separate loop's 0.1 V jump.
    [[nodiscard]] Real round_off_(Index b, bool cut, const Vector& x_prev, const Vector& x,
                                  Real h) const {
        const auto& br = graph_.branch(b);
        const auto at = [&](const Vector& y, Index i) { return i >= 0 ? std::abs(y[i]) : Real{0}; };
        Real v = 0, i = 0;
        for (const Index n : {br.from, br.to})
            for (const Vector* y : {&x_prev, &x}) v = std::max(v, std::abs(stamping::read_node_voltage(*y, n)));
        if (cut) {
            const Index iv = pool_.branch_var_id_for_inductor(b, graph_);
            i = std::max(at(x_prev, iv), at(x, iv));
            return Real{16} * std::numeric_limits<Real>::epsilon()
                * std::max(i, h / pool_.inductor_params(b).L * v);
        }
        for (Index e = 0; e < graph_.num_branches(); ++e) {
            const auto& be = graph_.branch(e);
            bool touches = false;
            for (const Index n : {br.from, br.to})
                touches = touches || (stamping::node_is_active(n) && n < graph_.num_nodes()
                                      && (be.from == n || be.to == n));
            if (!touches || !pool_.is_registered(e)) continue;
            const Index iv = pool_.is_voltage_source(e) ? pool_.branch_var_id_for_source(e, graph_)
                : pool_.kind_of(e) == DevicePool::StoredKind::Inductor
                    ? pool_.branch_var_id_for_inductor(e, graph_)
                    : pool_.branch_var_id_for_switch(e, graph_);
            i = std::max({i, at(x_prev, iv), at(x, iv)});
        }
        return Real{16} * std::numeric_limits<Real>::epsilon()
            * std::max(v, h / pool_.capacitor_params(b).C * i);
    }

    /// The minimum-energy projection of x_prev onto every constraint of the
    /// group (rows K, residual r = K x− − K x+, λ = (K M⁻¹ Kᵀ)⁻¹ r, dW =
    /// λ·r / 2), recorded once for the entering structure `d`.
    void record_group_(const std::vector<DependentStructure>& deps, const std::vector<Size>& grp,
                       const DependentStructure& d, bool cut,
                       const topology::SwitchStateMask& stamped, const Vector& x_prev,
                       const Vector& x, Real t_prev, long sample, bool on_impulse_error,
                       const char* engine, solver::SimulationResult& result, bool charges,
                       Real h) {
        std::vector<Index> st;
        for (const Size g : grp)
            for (const Index b : deps[g].states)
                if (std::find(st.begin(), st.end(), b) == st.end()) st.push_back(b);
        const auto nu = static_cast<Index>(st.size()), ng = static_cast<Index>(grp.size());
        Vector xa(nu), xb(nu), mi(nu);
        Real scale = 0, noise = 0;
        for (Index j = 0; j < nu; ++j) {
            const Index b = st[static_cast<Size>(j)];
            noise += round_off_(b, cut, x_prev, x, h);
            if (cut) {
                const Index v = pool_.branch_var_id_for_inductor(b, graph_);
                xa[j] = x_prev[v];
                xb[j] = x[v];
                mi[j] = Real{1} / pool_.inductor_params(b).L;
            } else {
                const auto& br = graph_.branch(b);
                xa[j] = stamping::read_node_voltage(x_prev, br.from) -
                        stamping::read_node_voltage(x_prev, br.to);
                xb[j] = stamping::read_node_voltage(x, br.from) -
                        stamping::read_node_voltage(x, br.to);
                mi[j] = Real{1} / pool_.capacitor_params(b).C;
            }
            scale += std::abs(xa[j]) + std::abs(xb[j]);
        }
        DenseMatrix k = DenseMatrix::Zero(ng, nu);
        Index row_d = 0;
        for (Index g = 0; g < ng; ++g) {
            const auto& ds = deps[grp[static_cast<Size>(g)]];
            if (&ds == &d) row_d = g;
            for (Size j = 0; j < ds.states.size(); ++j) {
                const auto c = std::find(st.begin(), st.end(), ds.states[j]) - st.begin();
                k(g, static_cast<Index>(c)) += static_cast<Real>(ds.signs[j]);
            }
        }
        const Vector r = k * (xa - xb);
        if (r.cwiseAbs().maxCoeff() <= Real{1e-12} * scale + noise) return;   // consistent already
        const DenseMatrix a = k * mi.asDiagonal() * k.transpose();
        const Vector lam = a.completeOrthogonalDecomposition().solve(r);   // redundant rows: least norm
        if (!lam.allFinite()) return;
        solver::ReinitRecord rec;
        rec.t = t_prev;
        rec.kind = cut ? "cut_set" : "capacitor_loop";
        std::vector<Index> els;
        for (const Size g : grp)
            for (const Index el : deps[g].elements) {
                const std::string nm(graph_.branch_name(el));
                if (std::find(rec.devices.begin(), rec.devices.end(), nm) == rec.devices.end()) {
                    rec.devices.push_back(nm);
                    els.push_back(el);
                }
            }
        for (const Index b : st) rec.states.emplace_back(graph_.branch_name(b));
        rec.lambda = lam[row_d];
        rec.dW = Real{0.5} * lam.dot(r);
        const Vector proj = xa - mi.cwiseProduct(k.transpose() * lam);
        rec.projection_gap = (proj - xb).cwiseAbs().maxCoeff();
        rec.sample = sample;
        rec.cause = cause_(d, stamped);
        if (charges && !cut) {
            const Vector ktl = k.transpose() * lam;   // C·Δv of each state: -(Kᵀλ)
            std::vector<Real> dq;
            for (Index j = 0; j < nu; ++j) dq.push_back(-ktl[j]);
            charges_(rec, els, st, dq, stamped, std::string_view{engine} == "pwl");
        }
        if (on_impulse_error) {
            std::string sts;
            for (const auto& s : rec.states) sts += (sts.empty() ? "" : ", ") + s;
            throw UnsupportedError(
                engine, "impulse", rec.devices.front(),
                std::string(stored_kind_name(pool_.kind_of(d.elements.front()))),
                std::format("on_impulse='error': at t = {} '{}' makes {} "
                            "dependent ({}); re-initialising them moves "
                            "{:.6g} {} and removes {:.6g} J.",
                            t_prev, rec.devices.front(), sts,
                            cut ? "an inductor cut-set" : "a capacitor loop",
                            rec.lambda, cut ? "V*s" : "C", rec.dW));
        }
        result.reinit_records.push_back(std::move(rec));
    }

    /// rec.charges: loop_charges through `els` from the states' jumps `dq` (C·Δv).
    void charges_(solver::ReinitRecord& rec, const std::vector<Index>& els,
                  const std::vector<Index>& st, const std::vector<Real>& dq,
                  const topology::SwitchStateMask& m, bool shares) const {
        const auto cap_out = [&](Index n) {
            Real s = 0;
            for (Size j = 0; j < st.size(); ++j) {
                const auto& br = graph_.branch(st[j]);
                if (br.from == n) s += dq[j];
                if (br.to == n) s -= dq[j];
            }
            return s;
        };
        const auto q = loop_charges(graph_, pool_, m, cap_out);
        for (const Index el : els) rec.charges.push_back(q[static_cast<Size>(el)]);
        list_source_charges(&rec, &rec + 1, graph_, pool_, q);
        if (shares) list_loop_shares(rec, graph_, pool_, q, m, cap_out);
    }

    /// The element of `d` whose bit changed since the last committed mode,
    /// a gated one first (the gate that entered the mode), else a diode of
    /// `d` that changed, else d's first element. Only `d`'s own elements:
    /// a switch toggling elsewhere on the same step is not the cause.
    [[nodiscard]] std::string cause_(const DependentStructure& d,
                                     const topology::SwitchStateMask& now) const {
        auto changed = [&](Index el, bool gated) {
            const long s = slot_[static_cast<std::size_t>(el)];
            return known_ && s >= 0 && pool_.is_registered(el) &&
                   (pool_.kind_of(el) != DevicePool::StoredKind::Diode) == gated &&
                   now.get(static_cast<Size>(s)) != prev_.get(static_cast<Size>(s));
        };
        for (const bool gated : {true, false})
            for (const Index el : d.elements)
                if (changed(el, gated)) return std::string(graph_.branch_name(el));
        return d.elements.empty() ? std::string{}
                                  : std::string(graph_.branch_name(d.elements.front()));
    }

    const topology::Graph& graph_;
    const DevicePool& pool_;
    std::vector<long> slot_;
    topology::SwitchStateMask prev_{Size{0}};
    bool known_ = false;
};

}  // namespace pulsim::pwl
