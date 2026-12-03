#pragma once

// =============================================================================
// Pulsim — what a probe / recorder reads from a device (step 9)
// =============================================================================
//
// add-unified-device-interface step 9, for add-probes-and-recorders. Every
// ported Newton kind's pin currents, power and outputs come from its LAW at
// the committed state — read-only functions of (x, the histories); nothing
// here writes state or needs a loop edit.
//
//   i_pin[r]  = f_r(x) + q̇_r          current INTO the device at pin r
//                                     (q̇_r: the committed rate, pins with q)
//   power     = Σ_r v_r·i_pin[r]       absorbed power (pin voltages from x)
//   f, q      = the law's values on its internal and local rows (the
//               device's state outputs: v and −λ of a saturable inductor,
//               −f and q_M of a Lauritzen diode, the IGBT tail's Q, ...)
//
// One branch can have TWO readings: an IGBT with a tail gives its static
// i_ss (`for_each_static_reading`, kind "IgbtLevel1") and the tail's
// delta (`for_each_stateful_reading`, kind "igbt_tail"), same `branch_id`;
// a recorder SUMS the readings of a branch.
//
// During a run the readings need the stepper's live `StatefulHistories`;
// the ONE call the stepper makes is specified in DECISIONS #31
// (`StepHooks::device_state(t, x, histories)` after `commit`).

#include "pulsim/device/device.hpp"
#include "pulsim/device/device_state.hpp"
#include "pulsim/pwl/interface_stamps.hpp"
#include "pulsim/pwl/nonlinear_refresh_mosfet_level1.hpp"
#include "pulsim/pwl/stateful_histories.hpp"
#include "pulsim/stamping/branch_coord.hpp"
#include "pulsim/topology/graph.hpp"

#include <array>
#include <cstddef>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <vector>

namespace pulsim::pwl {

struct DeviceReading {
    static constexpr std::size_t kMaxPins = 4, kMaxRows = 2;
    std::string_view kind;         ///< state-block name, or the kind-table name
    std::size_t index = 0;         ///< instance within its kind
    Index branch_id = -1;
    std::size_t n_pins = 0;
    std::array<Real, kMaxPins> i_pin{};
    Real power = Real{0};
    std::size_t n_rows = 0;        ///< internal + local rows
    std::array<Real, kMaxRows> f{}, q{};
};

namespace readings_detail {
template <class Law, std::size_t R>
DeviceReading make(std::string_view kind, std::size_t idx, Index branch,
                   const device::aux_t<Law>& aux,
                   const typename Law::template Params<Real>& p,
                   const std::array<Real, R>& xl, const std::array<Real, R>& qdot) {
    device::Out<Real, R> o;
    device::eval<Law>(aux, p, xl, o);
    DeviceReading d;
    d.kind = kind;
    d.index = idx;
    d.branch_id = branch;
    d.n_pins = Law::n_pins;
    for (std::size_t r = 0; r < Law::n_pins; ++r) {
        d.i_pin[r] = o.f[r] + qdot[r];
        d.power += xl[r] * d.i_pin[r];   // xl[r]: the pin voltage (ground 0)
    }
    d.n_rows = R - Law::n_pins;
    for (std::size_t r = Law::n_pins; r < R; ++r) {
        d.f[r - Law::n_pins] = o.f[r];
        d.q[r - Law::n_pins] = o.q[r];
    }
    return d;
}
// One kind's readings at x from its committed entries (for_each_stateful_reading's
// blocks; stateful_line_currents reads committed copies with them)
template <class Fn>
void coss_readings(const NonlinearCapacitorHistory& k, const Vector& x, Fn&& fn) {
    const auto nm = device::kStateBlocks[static_cast<std::size_t>(k.kBlock)].name;
    std::size_t i = 0;
    for (const auto& e : k.entries()) {
        const std::array<Index, 2> at{e.from, e.to};
        fn(make<iface::CossLaw, 2>(
            nm, i++, e.branch_id, iface::CossLaw::aux_from(e.params),
            iface::CossLaw::from(e.params), iface::gather<2>(x, at, 2),
            {e.i_prev, -e.i_prev}));
    }
}
template <class H, class Fn>
void local_readings(const H& k, const Vector& x, Fn&& fn) {
    using Law = typename iface::LocalLawOf<H>::type;
    const auto nm = device::kStateBlocks[static_cast<std::size_t>(k.kBlock)].name;
    std::size_t i = 0;
    for (const auto& e : k.entries()) {
        const auto at = iface::pins_of(e);
        constexpr std::size_t NP = std::tuple_size_v<decltype(at)>;
        std::array<Real, NP + 1> xl{};
        const auto v = iface::gather<NP>(x, at, NP);
        for (std::size_t r = 0; r < NP; ++r) xl[r] = v[r];
        xl[NP] = iface::q_of(e);   // the committed stored charge
        fn(make<Law, NP + 1>(nm, i++, e.branch_id, {}, Law::from(e.params), xl, {}));
    }
}
}  // namespace readings_detail

/// Visit every instance of the PORTED stateful kinds at the committed
/// state x: `fn(const DeviceReading&)`.
template <class Fn>
void for_each_stateful_reading(const StatefulHistories& hs, const Vector& x, Fn&& fn) {
    namespace rd = readings_detail;
    rd::coss_readings(hs.get<NonlinearCapacitorHistory>(), x, fn);
    {
        const auto& k = hs.get<SaturableInductorHistory>();
        std::size_t i = 0;
        for (const auto& e : k.entries()) {
            const std::array<Index, 3> at{e.from, e.to, e.branch_var_id};
            fn(rd::make<iface::SatLaw, 3>(
                device::kStateBlocks[static_cast<std::size_t>(k.kBlock)].name, i++, e.branch_id,
                iface::sat_aux(e, TrBdf2Stage::Trapezoidal), iface::SatLaw::from(e.params),
                iface::gather<3>(x, at, 2), {}));
        }
    }
    rd::local_readings(hs.get<LauritzenDiodeHistory>(), x, fn);
    rd::local_readings(hs.get<IgbtTailHistory>(), x, fn);
}

/// The stateful readings that read the committed histories, not the state
/// alone (a nonlinear capacitor's companion current, a Lauritzen diode's
/// stored charge), so they have no value at a point inside a step: the
/// restart rule's line points get them from the engine (StepLines::s_*), one
/// value per entry in this order: the nonlinear capacitors, then the
/// Lauritzen diodes. `scratch` holds the committed copies (it keeps its
/// capacity: no allocation once a run has sized it).
struct StatefulLineScratch {
    NonlinearCapacitorHistory nc;
    LauritzenDiodeHistory ld;
};
/// The index of branch `b` in that order, or -1 (a reading of the state alone).
[[nodiscard]] inline Index stateful_line_index(const StatefulHistories& hs, Index b) {
    Index k = 0;
    for (const auto& e : hs.get<NonlinearCapacitorHistory>().entries()) {
        if (e.branch_id == b) return k;
        ++k;
    }
    for (const auto& e : hs.get<LauritzenDiodeHistory>().entries()) {
        if (e.branch_id == b) return k;
        ++k;
    }
    return -1;
}
/// Each such device's pin-0 current at x as the histories `hs` would read
/// after a backward-Euler commit of `h` at x (the restart stages' rule, the
/// same call StatefulHistories::commit makes; `fresh`: the charge kinds'
/// K0/K1 of that base and h first, as stage_commit; else the last stamp's,
/// as the engine's own commit); h <= 0: as committed (no commit).
inline void stateful_line_currents(const StatefulHistories& hs, StatefulLineScratch& s,
                                   const Vector& x, Real h, bool fresh, std::vector<Real>& out) {
    namespace rd = readings_detail;
    const auto& nc0 = hs.get<NonlinearCapacitorHistory>();
    const auto& ld0 = hs.get<LauritzenDiodeHistory>();
    out.resize(nc0.entries().size() + ld0.entries().size());
    Real* o = out.data();
    const auto put = [&o](const DeviceReading& d) { *o++ = d.i_pin[0]; };
    if (!(h > Real{0})) {
        rd::coss_readings(nc0, x, put);
        rd::local_readings(ld0, x, put);
        return;
    }
    s.nc = nc0;   // copy-assignment: the vectors keep their capacity
    s.ld = ld0;
    if (hs.interface()) {
        iface::commit(s.nc, x, h, TrBdf2Stage::BackwardEuler);
        iface::commit(s.ld, x, h, TrBdf2Stage::BackwardEuler);
    } else {
        s.nc.commit(x, h, TrBdf2Stage::BackwardEuler);
        if (fresh) s.ld.begin_step(h, TrBdf2Stage::BackwardEuler);
        s.ld.commit(x, h, TrBdf2Stage::BackwardEuler);
    }
    rd::coss_readings(s.nc, x, put);
    rd::local_readings(s.ld, x, put);
}

namespace readings_detail {
/// The static Newton reading of branch `b` (if it is one): `fn(reading)`;
/// `n` counts the instances per kind (the reading's `index`).
template <class Fn>
void static_branch(const topology::Graph& graph, const DevicePool& pool, const Vector& x,
                   Index b, std::size_t (&n)[6], Fn&& fn) {
    namespace L = device::laws;
    using SK = DevicePool::StoredKind;
    const auto& br = graph.branch(b);
    if (br.kind != topology::BranchKind::Nonlinear || !pool.is_registered(br.id)) return;
    const auto sk = pool.kind_of(br.id);
    const auto two = [&](auto law, const auto& prm, std::size_t slot) {
        using Law = decltype(law);
        const std::array<Index, 2> at{br.from, br.to};
        fn(make<Law, 2>(stored_kind_name(sk), n[slot]++, br.id, {}, prm,
                        iface::gather<2>(x, at, 2), {}));
    };
    const auto three = [&](auto law, const auto& prm, const std::array<Index, 3>& at,
                           std::size_t slot) {
        using Law = decltype(law);
        fn(make<Law, 3>(stored_kind_name(sk), n[slot]++, br.id, {}, prm,
                        iface::gather<3>(x, at, 3), {}));
    };
    switch (sk) {
    case SK::NonlinearDiode:
        two(L::IdealDiode{}, L::IdealDiode::from(pool.nonlinear_diode_params(br.id)), 0);
        break;
    case SK::ShockleyDiode:
        two(L::ShockleyDiode{}, L::ShockleyDiode::from(pool.shockley_diode_params(br.id)), 1);
        break;
    case SK::ExcessLoss:
        two(L::ExcessLoss{}, L::ExcessLoss::from(pool.excess_loss_params(br.id)), 4);
        break;
    case SK::MosfetLevel1:
        three(L::MosfetLevel1{}, L::MosfetLevel1::from(pool.mosfet_level1_params(br.id)),
              detail::mosfet_level1_terminals(pool, br), 2);
        break;
    case SK::IgbtLevel1:
        three(L::IgbtLevel1{}, L::IgbtLevel1::from(pool.igbt_level1_params(br.id)),
              detail::igbt_level1_terminals(pool, br), 3);
        break;
    case SK::PmsmMna:
    case SK::InductionMachineMna: {
        // 9.1: a machine phase (phase -> neutral) solves its own current, so
        // its reading is a function of x alone: i, -i and the absorbed v·i
        const Real i = x[pool.branch_var_id_for_inductor(br.id, graph)];
        DeviceReading d;
        d.kind = stored_kind_name(sk);
        d.index = n[5]++;
        d.branch_id = br.id;
        d.n_pins = 2;
        d.i_pin[0] = i;
        d.i_pin[1] = -i;
        d.power = (stamping::read_node_voltage(x, br.from)
                   - stamping::read_node_voltage(x, br.to)) * i;
        fn(d);
        break;
    }
    default: break;
    }
}
}  // namespace readings_detail

/// Visit every static Newton branch (smooth / Shockley diode, MOSFET and
/// IGBT level 1, a machine phase) at x: each law is its model's body, the one both device
/// paths stamp (#44).
template <class Fn>
void for_each_static_reading(const topology::Graph& graph, const DevicePool& pool,
                             const Vector& x, Fn&& fn) {
    std::size_t n[6] = {0, 0, 0, 0, 0, 0};
    for (Index b = 0; b < graph.num_branches(); ++b) {
        readings_detail::static_branch(graph, pool, x, b, n, fn);
    }
}

/// The static Newton reading of the one branch `b` at x (the recorders'
/// per-step read: no walk over the other branches). False when `b` is not
/// a static Newton branch; `out.index` is 0.
[[nodiscard]] inline bool static_reading(const topology::Graph& graph, const DevicePool& pool,
                                         const Vector& x, Index b, DeviceReading& out) {
    std::size_t n[6] = {0, 0, 0, 0, 0, 0};
    bool seen = false;
    readings_detail::static_branch(graph, pool, x, b, n, [&](const DeviceReading& d) {
        out = d;
        seen = true;
    });
    return seen;
}

}  // namespace pulsim::pwl
