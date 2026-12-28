// =============================================================================
// DSED — the engine's own non-convergence failures are typed
// =============================================================================
//
// Each give-up site of PEDSimulator throws pulsim::ConvergenceFailure
// (a std::runtime_error, message text unchanged) with its kind, the
// simulated time and the device when one is known. One case per site.

#include <catch2/catch_test_macros.hpp>

#include "pulsim/builder/circuit_builder.hpp"
#include "pulsim/dsed/builder_adapter.hpp"
#include "pulsim/dsed/period_integrals.hpp"
#include "pulsim/dsed/scheduler.hpp"
#include "pulsim/errors/convergence.hpp"
#include "pulsim/models/switched_diode.hpp"
#include "pulsim/pwl/cache.hpp"
#include "pulsim/pwl/diode_event_state.hpp"
#include "pulsim/pwl/row_names.hpp"
#include "pulsim/topology/switch_state.hpp"

#include <cmath>
#include <functional>
#include <limits>
#include <numbers>
#include <string>
#include <vector>

using namespace pulsim;
using namespace pulsim::dsed;

namespace {

// One state, x' = f(t, x); a single constant mask.
struct ToySystem {
    std::function<Real(Real, Real)> f;
    [[nodiscard]] bool current_mask() const noexcept { return false; }
    void set_mask(bool) noexcept {}
    [[nodiscard]] Vector rhs(Real t, const Vector& x) const {
        Vector d(1);
        d << f(t, x[0]);
        return d;
    }
};
struct NoSwitch {
    [[nodiscard]] bool operator()(Real) const noexcept { return false; }
};

ConvergenceFailure run_toy(std::function<Real(Real, Real)> f, Real dt_max, Real t_end,
                           std::size_t max_steps = 10'000'000) {
    ToySystem sys{std::move(f)};
    PEDSimulator sim{sys, NoSwitch{}, PIController{1e-6, 1e-9}, EventPredictor{}, Real{1e-9}, dt_max};
    sim.set_max_steps(max_steps);
    Vector x0 = Vector::Zero(1);
    try {
        (void)sim.simulate(x0, t_end);
    } catch (const ConvergenceFailure& e) {
        return e;
    }
    FAIL("no ConvergenceFailure thrown");
    return ConvergenceFailure(ConvergenceKind::NaN, 0, "", "");
}

struct ZeroMask {
    Size n;
    [[nodiscard]] topology::SwitchStateMask operator()(Real) const {
        return topology::SwitchStateMask(n);
    }
};

// The binding's wiring (python/dsed_bindings.cpp, run_ped_native_builder):
// two predicates per PWL diode, diode commutation on, optionally the LCP.
ConvergenceFailure run_builder(builder::CircuitBuilder& b, Real t_end, Real lcp_h_e,
                               int settle_cap = 64, Real chatter_floor = -1.0) {
    pwl::PwlStateSpaceCache cache{b.graph(), b.pool()};
    using Adapter = NativeCircuitBuilderAdapter<>;
    Adapter ad{b.graph(), b.pool(), cache};
    EventPredictor pred;
    std::vector<SchedulerDiode> diodes;
    pwl::DiodeEventState census(ad.graph(), ad.pool());
    const topology::SwitchStateMask owned = census.diode_owned_bits();
    for (const auto& d : census.entries()) {
        std::string label = pwl::branch_label(ad.graph(), d.branch_id);
        const Adapter* a = &ad;
        const Index from = d.from, to = d.to;
        const auto prm = d.params();
        for (const bool on : {false, true}) {
            const auto type = on ? PredicateType::DiodeOff : PredicateType::DiodeOn;
            pred.add_predicate(EventPredicate{
                .name = label + (on ? " turns OFF" : " turns ON"),
                .fn = [a, from, to, prm, on](Real t, const Vector& x) {
                    return models::SwitchedDiode::crossing_signal(
                        on, a->node_pair_voltage(from, to, t, x), prm);
                },
                .type = type,
                .priority = default_priority(type),
                .aux_index = static_cast<int>(d.switch_idx),
                .required_bit = on ? 1 : 0,
            });
        }
        diodes.push_back(SchedulerDiode{d.switch_idx, d.from, d.to, d.g_on, d.g_off,
                                        d.V_th, d.V_f, std::move(label)});
    }
    const auto n_sw = static_cast<Size>(ad.graph().num_switches());
    PEDSimulator<Adapter, ZeroMask> sim(ad, ZeroMask{n_sw}, PIController{1e-6, 1e-9},
                                        std::move(pred), Real{1e-9}, Real{1e-5}, 1);   // simulate()'s defaults
    sim.enable_diode_commutation(owned, topology::SwitchStateMask(n_sw), std::move(diodes));
    sim.set_event_projection(true);
    sim.set_settle_round_cap(settle_cap);
    sim.set_chatter_advance_floor(chatter_floor);
    if (lcp_h_e > 0) sim.enable_mode_lcp(lcp_h_e, ad.passivity());
    ad.set_mask(topology::SwitchStateMask(n_sw));
    const Vector x0 = Vector::Zero(ad.n_state());
    try {
        (void)sim.simulate(x0, t_end);
    } catch (const ConvergenceFailure& e) {
        return e;
    }
    FAIL("no ConvergenceFailure thrown");
    return ConvergenceFailure(ConvergenceKind::NaN, 0, "", "");
}

// Bridges fed by 100 V 50 Hz sines through 0.2 mH, 6 degrees apart, with
// PWL diodes (g_on 1e3, g_off 1e-9): each on its own 200 uF || 50 ohm,
// or all paralleled on one 2 mF || 5 ohm bus.
void bridge_bank(builder::CircuitBuilder& b, int n, Real vth, bool shared) {
    const char* ph[3] = {"a", "b", "c"};
    const Real ang[3] = {0.0, -120.0, 120.0};
    for (int k = 0; k < n; ++k) {
        const std::string pk = shared ? "p" : "p" + std::to_string(k);
        const std::string nk = shared ? "n" : "n" + std::to_string(k);
        for (int i = 0; i < 3; ++i) {
            const std::string s = "s" + std::to_string(k) + ph[i];
            const std::string x = "x" + std::to_string(k) + ph[i];
            b.add_sine_voltage_source("V" + std::to_string(k) + ph[i], s, "gnd", 0.0, 100.0, 50.0,
                                      (ang[i] + 6.0 * k) * std::numbers::pi / 180.0);
            b.add_inductor("L" + std::to_string(k) + ph[i], s, x, 0.2e-3);
            b.add_diode("Dt" + std::to_string(k) + ph[i], x, pk, 1e3, 1e-9, vth);
            b.add_diode("Db" + std::to_string(k) + ph[i], nk, x, 1e3, 1e-9, vth);
        }
        if (!shared) {
            b.add_capacitor("C" + std::to_string(k), pk, nk, 200e-6);
            b.add_resistor("R" + std::to_string(k), pk, nk, 50.0);
            b.add_resistor("Rg" + std::to_string(k), nk, "gnd", 1e6);
        }
    }
    if (shared) {
        b.add_capacitor("C", "p", "n", 2e-3);
        b.add_resistor("R", "p", "n", 5.0);
        b.add_resistor("Rg", "n", "gnd", 1e6);
    }
}

}  // namespace

TEST_CASE("ConvergenceFailure: a non-finite RK45 step is kind nan",
          "[v2][dsed][convergence]") {
    const auto e = run_toy([](Real, Real) { return std::numeric_limits<Real>::quiet_NaN(); },
                           Real{1e-6}, Real{1e-3});
    REQUIRE(e.kind() == ConvergenceKind::NaN);
    REQUIRE(std::string{e.kind_name()} == "nan");
    REQUIRE(std::string{e.what()}.find("NaN/Inf") != std::string::npos);
}

TEST_CASE("ConvergenceFailure: an integrator grinding on a 1e-12 s mode is kind no_progress",
          "[v2][dsed][convergence]") {
    const auto e = run_toy([](Real, Real x) { return Real{-1e12} * (x - Real{1}); },
                           Real{1e-4}, Real{1.0});
    REQUIRE(e.kind() == ConvergenceKind::NoProgress);
    REQUIRE(e.time() > 0.0);
    REQUIRE(std::string{e.what()}.find("no meaningful progress") != std::string::npos);
}

TEST_CASE("ConvergenceFailure: the step cap is kind max_steps",
          "[v2][dsed][convergence]") {
    // dt_max = 1 ns over 1 s: every 100k steps advance 1e-4 s (>= 100*dt_max,
    // so no stall). The cap is the test hook's 50k (the 10M default took
    // 120 s on the unoptimised coverage build): reached at t ~ 5e-5 s.
    const auto e = run_toy([](Real, Real) { return Real{0}; }, Real{1e-9}, Real{1.0}, 50'000);
    REQUIRE(e.kind() == ConvergenceKind::MaxSteps);
    REQUIRE((e.time() > 4.9e-5 && e.time() < 5.1e-5));
    REQUIRE(std::string{e.what()} == "PEDSimulator: exceeded max-step cap");
}

TEST_CASE("ConvergenceFailure: a settle that hits its round cap is kind settle",
          "[v2][dsed][convergence]") {
    // Five bridges paralleled on one bus, no guard: the pairs fight at rest.
    // Whether that fight settles inside 64 rounds is a rounding outcome (it
    // stopped hitting the cap when the exact propagator's eigenpairs changed),
    // so the cap is the test hook's 1 round: any event where a diode flips.
    builder::CircuitBuilder b;
    bridge_bank(b, 5, 0.0, true);
    const auto e = run_builder(b, 0.02, 0.0, 1);
    REQUIRE(e.kind() == ConvergenceKind::Settle);
    REQUIRE(e.time() < 1e-9);
    REQUIRE(std::string{e.what()}.find("did not settle after 1 rounds") != std::string::npos);
}

TEST_CASE("ConvergenceFailure: a chattering diode is kind chatter and named",
          "[v2][dsed][convergence]") {
    // The guard counts > 32 fires of one diode in a row, each with no time advance the
    // locator resolves (2 t_tol). No circuit reaches that loop deterministically (the
    // ten-bridge bank at rest chattered on Eigen 5 but not on Eigen 3.4.0), so the test
    // hook raises the floor to 1 us: a 500 MHz half-wave rectifier's fires, 1 ns apart
    // (tau = 1 ps: it really commutes twice per 2 ns period), all count. Without the hook
    // that rectifier is not refused as chatter (test_convergence_failure_typed.py).
    builder::CircuitBuilder b;
    b.add_sine_voltage_source("V", "s", "gnd", 0.0, 10.0, 5e8, 0.0);
    b.add_diode("D1", "s", "o", 1e3, 1e-9, 0.0);
    b.add_resistor("R", "o", "gnd", 1e3);
    b.add_capacitor("C", "o", "gnd", 1e-15);
    const auto e = run_builder(b, 1e-6, 0.0, 64, 1e-6);
    REQUIRE(e.kind() == ConvergenceKind::Chatter);
    REQUIRE(e.device().rfind("D1 ", 0) == 0);   // "D1 (branch #N)"
    REQUIRE(e.time() < 2e-7);
    REQUIRE(std::string{e.what()}.find(e.device() + " is chattering") != std::string::npos);
}

// The end-of-run diode-law check every simulate() runs (set_diode_law_check(0) to skip): a stored sample whose
// mask has D ON while the circuit drives it backwards is refused, typed.
TEST_CASE("A stored sample breaking the diode law throws DiodeLawViolation",
          "[v2][dsed][diode_law]") {
    builder::CircuitBuilder b;
    b.add_voltage_source("V", "s", "gnd", -10.0);
    b.add_resistor("R", "s", "a", 1.0);
    b.add_diode("D", "a", "k", 1e3, 1e-9, 0.0);
    b.add_capacitor("C", "k", "gnd", 1e-6);
    b.add_resistor("RL", "k", "gnd", 100.0);
    pwl::PwlStateSpaceCache cache{b.graph(), b.pool()};
    using Adapter = NativeCircuitBuilderAdapter<>;
    Adapter ad{b.graph(), b.pool(), cache};
    std::vector<SchedulerDiode> diodes;
    pwl::DiodeEventState census(ad.graph(), ad.pool());
    for (const auto& d : census.entries())
        diodes.push_back(SchedulerDiode{d.switch_idx, d.from, d.to, d.g_on, d.g_off, d.V_th,
                                        d.V_f, pwl::branch_label(ad.graph(), d.branch_id)});
    const Size di = diodes.front().switch_idx;
    const auto n_sw = static_cast<Size>(ad.graph().num_switches());
    PEDSimulator<Adapter, ZeroMask> sim(ad, ZeroMask{n_sw}, PIController{1e-6, 1e-9},
                                        EventPredictor{}, Real{1e-9}, Real{1e-5}, 1);
    sim.enable_diode_commutation(census.diode_owned_bits(), topology::SwitchStateMask(n_sw),
                                 std::move(diodes));
    ad.set_mask(topology::SwitchStateMask(n_sw));
    auto res = sim.simulate(Vector::Zero(ad.n_state()), 1e-5);   // D stays OFF: no refusal
    REQUIRE_FALSE(res.sample_masks.back().get(di));
    res.sample_masks.back().set(di, true);                        // D ON against -10 V
    try {
        sim.check_diode_law(res);
        FAIL("no DiodeLawViolation thrown");
    } catch (const DiodeLawViolation& e) {
        REQUIRE(e.diode().rfind("D", 0) == 0);
        REQUIRE(e.time() == res.times.back());
    }
    sim.set_diode_law_check(0.0);
    REQUIRE_NOTHROW(sim.check_diode_law(res));
    // a left limit at an event is checked under the mask that produced it
    sim.set_diode_law_check(1e-3);
    res.sample_masks.back().set(di, false);
    REQUIRE_NOTHROW(sim.check_diode_law(res));
    res.pre_event_index.push_back(res.times.size() - 1);
    res.pre_event_states.push_back(res.states.back());
    res.step_masks.back().set(di, true);
    REQUIRE_THROWS_AS(sim.check_diode_law(res), DiodeLawViolation);
}

// An event the locator placed at its band exit g = -B (the drift branch) widens the
// law check at that event's left limit only, for the fired diode and the diodes its
// event switches the same way; a wrong mode elsewhere, of a diode that does not switch
// there, or past 2B + band, is still refused (the control of the allowance).
TEST_CASE("The band-exit allowance covers its event row only", "[v2][dsed][diode_law]") {
    builder::CircuitBuilder b;
    b.add_voltage_source("V", "s", "gnd", -10.0);
    b.add_resistor("R", "s", "a", 1.0);
    for (const char* k : {"1", "2"}) {
        const std::string n = std::string{"k"} + k;
        b.add_diode(std::string{"D"} + k, "a", n, 1e3, 1e-9, 0.0);
        b.add_capacitor(std::string{"C"} + k, n, "gnd", 1e-6);
        b.add_resistor(std::string{"RL"} + k, n, "gnd", 100.0);
    }
    pwl::PwlStateSpaceCache cache{b.graph(), b.pool()};
    using Adapter = NativeCircuitBuilderAdapter<>;
    Adapter ad{b.graph(), b.pool(), cache};
    std::vector<SchedulerDiode> diodes;
    pwl::DiodeEventState census(ad.graph(), ad.pool());
    for (const auto& d : census.entries())
        diodes.push_back(SchedulerDiode{d.switch_idx, d.from, d.to, d.g_on, d.g_off, d.V_th,
                                        d.V_f, pwl::branch_label(ad.graph(), d.branch_id)});
    REQUIRE(diodes.size() == 2);
    const Size d1 = diodes[0].switch_idx, d2 = diodes[1].switch_idx;
    const Index d2_from = diodes[1].from, d2_to = diodes[1].to;
    const auto n_sw = static_cast<Size>(ad.graph().num_switches());
    PEDSimulator<Adapter, ZeroMask> sim(ad, ZeroMask{n_sw}, PIController{1e-6, 1e-9},
                                        EventPredictor{}, Real{1e-9}, Real{1e-5}, 1);
    sim.enable_diode_commutation(census.diode_owned_bits(), topology::SwitchStateMask(n_sw),
                                 std::move(diodes));
    ad.set_mask(topology::SwitchStateMask(n_sw));
    auto res = sim.simulate(Vector::Zero(ad.n_state()), 1e-5);   // both OFF under -10 V
    const std::size_t ns = res.times.size();
    REQUIRE(ns >= 2);
    REQUIRE_NOTHROW(sim.check_diode_law(res));
    // a turn-off of D1 at the last sample whose left limit reads D1 ON at rest: the source
    // drives -10 A back through it (v_a = -10/1001 V), refused while (2B + band)·g_on < 10 A
    const auto event_at = [&](std::size_t k, bool d2_step, bool d2_post) {
        auto r = res;
        r.pre_event_index.push_back(k);
        r.pre_event_states.push_back(r.states[k]);
        r.step_masks[k].set(d1, true);
        r.sample_masks[k].set(d1, false);
        r.step_masks[k].set(d2, d2_step);
        r.sample_masks[k].set(d2, d2_post);
        return r;
    };
    const Real t_ev = res.times[ns - 1];
    REQUIRE_THROWS_AS(sim.check_diode_law(event_at(ns - 1, false, false)), DiodeLawViolation);
    sim.note_band_exit(t_ev, static_cast<int>(d1), 1e-3, true);   // (2B + band)·g_on ~ 2 A
    REQUIRE_THROWS_AS(sim.check_diode_law(event_at(ns - 1, false, false)), DiodeLawViolation);
    sim.note_band_exit(t_ev, static_cast<int>(d1), 1.0, true);    // ~ 2e3 A: covered
    REQUIRE_NOTHROW(sim.check_diode_law(event_at(ns - 1, false, false)));
    // D2 commuted with D1 by the same event: the same allowance
    REQUIRE_NOTHROW(sim.check_diode_law(event_at(ns - 1, true, false)));
    // D2 OFF across the event (no commutation there) and forward-biased by ~1 V at that
    // left limit only (its capacitor at -1 V there; its sample row reads -10 V, lawful):
    // refused on its own band (rel·v_pk = 0.01 V), though D1's allowance (~2 V) covers 1 V
    auto m_ev = topology::SwitchStateMask(n_sw);
    m_ev.set(d1, true);
    ad.set_mask(m_ev);
    Vector x_fwd = Vector::Zero(ad.n_state());
    for (Index i = 0; i < x_fwd.size(); ++i) {
        Vector xi = Vector::Zero(ad.n_state());
        xi[i] = -1.0;
        if (ad.node_pair_voltage(d2_from, d2_to, t_ev, xi) > 0.5) x_fwd = xi;
    }
    ad.set_mask(topology::SwitchStateMask(n_sw));
    REQUIRE(x_fwd.minCoeff() == -1.0);
    try {
        auto r = event_at(ns - 1, false, false);
        r.pre_event_states.pop_back();   // the last left limit, replaced
        r.pre_event_states.push_back(x_fwd);
        sim.check_diode_law(r);
        FAIL("no DiodeLawViolation thrown");
    } catch (const DiodeLawViolation& e) {
        REQUIRE(e.diode().rfind("D2", 0) == 0);
    }
    // the same wrong left limit at another instant: refused
    REQUIRE_THROWS_AS(sim.check_diode_law(event_at(ns - 2, false, false)), DiodeLawViolation);
}

// A located turn-on's left limit sits past the crossing by the locator's time
// resolution: t_tol = 1e-12 of a 1 us step, 1e-18 s, times dv/dt = 3 mA / 10 nF
// = 3e5 V/s: +3e-13 V on the OFF side, ~6x the law check's band there (the
// propagator's error x the 159 V forced amplitude: 3.6e-14 V). The law check
// allows that row the root's own read (as a band exit); a state 1e-11 V past it
// is still refused (the control).
TEST_CASE("A located crossing's overshoot is its event row's allowance, no more",
          "[v2][dsed][diode_law]") {
    builder::CircuitBuilder b;
    b.add_sine_current_source("I1", "a", "gnd", 1.0, 1.001, 1e5);   // dips to -1 mA each 10 us
    b.add_diode_branch("D", "a", "gnd", 0.0, 1e-9);
    b.add_capacitor("CD", "a", "gnd", 10e-9);
    pwl::PwlStateSpaceCache cache{b.graph(), b.pool()};
    using Adapter = NativeCircuitBuilderAdapter<>;
    Adapter ad{b.graph(), b.pool(), cache};
    EventPredictor pred;
    auto diodes = add_diode_predicates(ad, pred);
    const auto n_sw = static_cast<Size>(ad.graph().num_switches());
    PEDSimulator<Adapter, ZeroMask> sim(ad, ZeroMask{n_sw}, PIController{1e-6, 1e-9},
                                        std::move(pred), Real{1e-9}, Real{1e-6}, 1);
    sim.enable_diode_commutation(diodes.owned, topology::SwitchStateMask(n_sw), diodes.list);
    sim.set_event_projection(true);
    ad.set_mask(topology::SwitchStateMask(n_sw));
    PEDResult<topology::SwitchStateMask> res;
    REQUIRE_NOTHROW(res = sim.simulate(Vector::Zero(ad.n_state()), 400e-6));   // refused at 87.6 us before
    REQUIRE(res.n_events >= 80);
    // the turn-ons' left limits: OFF before, ON after, read on the OFF side
    const Size di = diodes.list.front().switch_idx;
    std::size_t j_on = res.pre_event_index.size();
    for (std::size_t j = 0; j < res.pre_event_index.size(); ++j) {
        const std::size_t k = res.pre_event_index[j];
        if (!res.step_masks[k].get(di) && res.sample_masks[k].get(di)) { j_on = j; break; }
    }
    REQUIRE(j_on < res.pre_event_index.size());
    REQUIRE_NOTHROW(sim.check_diode_law(res));
    // the same row 1e-11 V forward: ~15x the root's read (3e-13 V) and past twice it plus
    // the band, refused (the allowance is the overshoot, not a blanket)
    REQUIRE(ad.n_state() == 1);
    auto r = res;   // a second left limit at that event row (same instant, same masks)
    r.pre_event_index.push_back(res.pre_event_index[j_on]);
    r.pre_event_states.push_back(Vector(res.pre_event_states[j_on]) + Vector::Constant(1, 1e-11));
    REQUIRE_THROWS_AS(sim.check_diode_law(r), DiodeLawViolation);
}
