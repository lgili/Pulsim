// add-kernel-simulation-object: sim::RunOptions, the option x engine table
// and the sim::Simulation facade, from C++ with no Python.

#include <catch2/catch_test_macros.hpp>

#include "pulsim/analysis/cancellation.hpp"
#include "pulsim/builder/circuit_builder.hpp"
#include "pulsim/errors/convergence.hpp"
#include "pulsim/ir/circuit.hpp"
#include "pulsim/sim/options.hpp"
#include "pulsim/sim/simulation.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <vector>
#include <cmath>
#include <set>
#include <string>
#include <type_traits>

using namespace pulsim;

namespace {

// A buck with a Shockley freewheel diode: a Newton device the facade must
// stamp without being handed a refresh. dt = 2^-20 s so that a split at a
// grid point lands on the same binary instants as the continuous run.
constexpr Real kDt = 1.0 / 1048576.0;

builder::CircuitBuilder shockley_buck() {
    builder::CircuitBuilder b;
    b.add_voltage_source("Vin", "in", "gnd", 24.0);
    b.add_switch("S", "in", "sw", 1e3, 1e-9);
    b.add_shockley_diode("D", "gnd", "sw");
    b.add_inductor("L", "sw", "out", 100e-6);
    b.add_capacitor("C", "out", "gnd", 10e-6);
    b.add_resistor("R", "out", "gnd", 5.0);
    return b;
}

topology::SwitchStateMask gate(Real t) {
    topology::SwitchStateMask m(1);
    const Real period = 64 * kDt;
    m.set(0, std::fmod(t, period) < 0.4 * period);
    return m;
}

}  // namespace

TEST_CASE("the option table covers every option once", "[sim][options]") {
    std::set<std::string_view> seen;
    for (const auto& o : sim::kRunOptionTable) {
        REQUIRE(seen.insert(o.name).second);
        REQUIRE(o.engines != 0);
        // An option some engine refuses names the mechanism it lacks.
        if (o.engines != sim::kEvery) REQUIRE(!o.why.empty());
    }
    REQUIRE(sim::find_option("store_every")->honoured_by(sim::Engine::FixedTrap));
    REQUIRE(sim::find_option("store_every")->honoured_by(sim::Engine::TrBdf2));   // 8.1
    REQUIRE(!sim::find_option("discontinuity_restart")->honoured_by(sim::Engine::TrBdf2));
    REQUIRE(!sim::find_option("rtol")->honoured_by(sim::Engine::FixedTrap));
}

TEST_CASE("RunOptions resolves to the drivers' defaults", "[sim][options]") {
    sim::RunOptions o;
    o.t_end = 1e-3;
    o.dt = 1e-6;
    const auto s = sim::to_simulation_options(o);
    const solver::SimulationOptions d;
    REQUIRE(s.max_newton_iterations == d.max_newton_iterations);
    REQUIRE(s.max_event_iterations == d.max_event_iterations);
    REQUIRE(s.tol_newton_dx == d.tol_newton_dx);
    REQUIRE(s.max_dt_halvings == d.max_dt_halvings);
    REQUIRE(s.newton_roundoff_budget == d.newton_roundoff_budget);
    REQUIRE(s.store_every == 1);
    const auto t = sim::to_trbdf2_options(o);
    REQUIRE(t.rtol == sim::Defaults::rtol_variable);
    REQUIRE(t.atol == sim::Defaults::atol_variable);
    REQUIRE(t.h_max == 1e-6);
    // Zero is a value, not "default".
    o.max_newton_iterations = 0;
    REQUIRE_THROWS_AS(sim::to_simulation_options(o), sim::OptionsError);
    o.max_newton_iterations.reset();
    o.max_event_iterations = 0;
    REQUIRE(sim::to_simulation_options(o).max_event_iterations == 0);
    REQUIRE_THROWS_AS(sim::to_trbdf2_options(o), UnsupportedError);
    // device_path reaches both drivers; the exact engine refuses it by name.
    o.max_event_iterations.reset();
    o.device_path = device::DevicePath::Interface;
    REQUIRE(sim::to_simulation_options(o).device_path == device::DevicePath::Interface);
    REQUIRE(sim::to_trbdf2_options(o).device_path == device::DevicePath::Interface);
    const auto refused = sim::option_refusals(sim::requested_options(o),
                                              sim::Engine::Dsed);
    REQUIRE(refused == std::vector<std::string_view>{"device_path"});
    // integrator='esdirk43' reaches the variable step; the fixed clock refuses it.
    o.device_path = device::DevicePath::Legacy;
    o.integrator_esdirk43 = true;
    REQUIRE(sim::to_trbdf2_options(o).integrator == 1);
    REQUIRE(sim::option_refusals(sim::requested_options(o), sim::Engine::FixedTrap)
            == std::vector<std::string_view>{"integrator"});
    REQUIRE(sim::option_refusals(sim::requested_options(o), sim::Engine::TrBdf2).empty());
}

TEST_CASE("Simulation matches the fixed-step driver bit for bit with no "
          "refresh argument", "[sim][facade]") {
    auto b = shockley_buck();
    const auto circuit = ir::Circuit::from_builder(b);
    sim::RunOptions o;
    o.engine = sim::EngineChoice::Pwl;
    o.t_end = 512 * kDt;
    o.dt = kDt;
    sim::Simulation s{circuit, o};
    s.set_switch_fn(gate);
    const auto r = s.run();
    REQUIRE(s.plan().engine == sim::Engine::FixedTrap);

    // The driver called directly, as pulsim.simulate() calls it.
    auto rb = circuit.to_builder();
    pwl::PwlStateSpaceCache cache(rb.graph(), rb.pool());
    cache.share_symbolic(circuit.symbolic_plan());
    cache.build_lazy(kDt);
    const auto ref = solver::run_transient(cache, rb.graph(), rb.pool(),
                                           sim::to_simulation_options(o), gate);
    REQUIRE(r.times == ref.times);
    REQUIRE(r.states.size() == ref.states.size());
    for (std::size_t k = 0; k < r.states.size(); ++k) {
        REQUIRE((r.states[k].array() == ref.states[k].array()).all());
    }
    // The diode conducted (a missing Newton stamp would leave it open).
    const Index sw = rb.node_id_of("sw");
    Real vmin = 0;
    for (const auto& x : r.states) vmin = std::min(vmin, x[sw]);
    REQUIRE(vmin < -0.3);
}

TEST_CASE("run_until + snapshot + restore reproduce a continuous fixed-step "
          "run exactly", "[sim][facade]") {
    const auto circuit = ir::Circuit::from_builder(shockley_buck());
    sim::RunOptions o;
    o.engine = sim::EngineChoice::Pwl;
    o.t_end = 512 * kDt;
    o.dt = kDt;
    sim::Simulation whole{circuit, o};
    whole.set_switch_fn(gate);
    const auto full = whole.run();

    sim::Simulation first{circuit, o};
    first.set_switch_fn(gate);
    const auto a = first.run_until(200 * kDt);
    sim::Simulation second{circuit, o};
    second.set_switch_fn(gate);
    second.restore(first.snapshot());
    const auto b = second.run();
    // Row 0 of the resumed run is the snapshot state (the last row of a).
    REQUIRE(a.states.size() + b.states.size() - 1 == full.states.size());
    for (std::size_t k = 0; k < full.states.size(); ++k) {
        const auto& x = k < a.states.size() ? a.states[k]
                                            : b.states[k - a.states.size() + 1];
        REQUIRE((x.array() == full.states[k].array()).all());
    }
}

TEST_CASE("Simulation refuses by name before running", "[sim][facade]") {
    const auto circuit = ir::Circuit::from_builder(shockley_buck());
    sim::RunOptions o;
    o.t_end = 1e-4;
    o.engine = sim::EngineChoice::TrBdf2;
    o.discontinuity_restart = true;
    o.max_dt_halvings = 3;
    try {
        sim::Simulation s{circuit, o};
        FAIL("no refusal");
    } catch (const UnsupportedError& e) {
        REQUIRE(e.engine() == "trbdf2");
        REQUIRE(e.feature() == "max_dt_halvings");  // the first, in table order
        const std::string what = e.what();
        REQUIRE(what.find("discontinuity_restart") != std::string::npos);  // every one
    }
    o.engine = sim::EngineChoice::Exact;
    REQUIRE_THROWS_AS((sim::Simulation{circuit, o}), UnsupportedError);
    o.engine = sim::EngineChoice::Pwl;  // pwl needs a step
    o.discontinuity_restart.reset();
    o.max_dt_halvings.reset();
    REQUIRE_THROWS_AS((sim::Simulation{circuit, o}), sim::OptionsError);
    // 'auto' with a dt is the fixed step, and says why.
    o.engine = sim::EngineChoice::Auto;
    o.dt = kDt;
    sim::Simulation a{circuit, o};
    REQUIRE(a.plan().engine == sim::Engine::FixedTrap);
    REQUIRE(!a.plan().route_reasons.empty());
    // 'auto' without one and an option only the fixed step honours.
    o.dt.reset();
    o.discontinuity_restart = true;
    REQUIRE_THROWS_AS((sim::Simulation{circuit, o}), UnsupportedError);
    // store_every on trbdf2 (8.1): the accepted grid decimated, rows the full run's
    o.discontinuity_restart.reset();
    o.engine = sim::EngineChoice::TrBdf2;
    const auto full = sim::Simulation{circuit, o}.run();
    o.store_every = 4;
    const auto dec = sim::Simulation{circuit, o}.run();
    REQUIRE(dec.times.size() < full.times.size());
    REQUIRE(dec.times.back() == full.times.back());
    Size j = 0;
    for (Size k = 0; k < full.times.size() && j < dec.times.size(); ++k) {
        if (full.times[k] != dec.times[j]) continue;
        REQUIRE((full.states[k].array() == dec.states[j].array()).all());
        ++j;
    }
    REQUIRE(j == dec.times.size());
}

TEST_CASE("the caller's circuit is never changed by the preflight",
          "[sim][facade]") {
    // A floating node behind a capacitor: the preflight ties it.
    builder::CircuitBuilder b;
    b.add_voltage_source("V", "in", "gnd", 1.0);
    b.add_resistor("R", "in", "a", 1e3);
    b.add_capacitor("C", "a", "f", 1e-9);
    b.add_capacitor("C2", "f", "f2", 1e-9);
    b.add_resistor("R2", "f2", "f3", 1e3);
    const auto circuit = ir::Circuit::from_builder(b);
    const auto n0 = circuit.devices().size();
    sim::RunOptions o;
    o.t_end = 1e-6;
    o.dt = 1e-8;
    sim::Simulation s{circuit, o};
    REQUIRE(circuit.devices().size() == n0);
    REQUIRE(s.circuit().devices().size() == n0 + s.plan().ties.size());
}

TEST_CASE("every pulsim error is a PulsimError and keeps its std base",
          "[sim][errors]") {
    const auto circuit = ir::Circuit::from_builder(shockley_buck());
    sim::RunOptions o;
    o.t_end = 1e-4;
    o.engine = sim::EngineChoice::Pwl;  // no dt
    try {
        sim::Simulation s{circuit, o};
        FAIL("no refusal");
    } catch (const PulsimError& e) {
        REQUIRE(dynamic_cast<const std::invalid_argument*>(&e) != nullptr);
        REQUIRE(std::string(e.message()).find("dt") != std::string::npos);
    }
    o.engine = sim::EngineChoice::Exact;
    REQUIRE_THROWS_AS((sim::Simulation{circuit, o}), PulsimError);
    STATIC_REQUIRE(std::is_base_of_v<PulsimError, solver::SimulationAborted>);
    STATIC_REQUIRE(std::is_base_of_v<PulsimError, ConvergenceFailure>);
    STATIC_REQUIRE(std::is_base_of_v<PulsimError, analysis::Cancelled>);
    STATIC_REQUIRE(std::is_base_of_v<std::runtime_error, analysis::Cancelled>);
}

TEST_CASE("the object keeps one cache and lands offset ticks on the grid",
          "[sim][facade]") {
    const auto circuit = ir::Circuit::from_builder(shockley_buck());
    sim::RunOptions o;
    o.engine = sim::EngineChoice::Pwl;
    o.t_end = 64 * kDt;
    o.dt = kDt;
    sim::Simulation s{circuit, o};
    s.set_switch_fn(gate);
    const auto* cache = &s.cache();
    std::vector<Real> hits;
    s.add_tick(16 * kDt, [&hits](Real t, const Vector&) { hits.push_back(t); },
               4 * kDt);
    (void)s.run_until(32 * kDt);
    (void)s.run();
    REQUIRE(&s.cache() == cache);
    // t_start + offset + k*period, k = 0..3, across the split.
    REQUIRE(hits == std::vector<Real>{4 * kDt, 20 * kDt, 36 * kDt, 52 * kDt});
}

TEST_CASE("the exact engine's refusal names the device and the engine",
          "[sim][facade][errors]") {
    // add-kernel-simulation-object 10.3: a Shockley diode is a Newton device
    // the exact engine does not run; the object names it before refusing the
    // engine as a whole.
    const auto circuit = ir::Circuit::from_builder(shockley_buck());
    sim::RunOptions o;
    o.t_end = 1e-4;
    o.engine = sim::EngineChoice::Exact;
    try {
        sim::Simulation s{circuit, o};
        FAIL("no refusal");
    } catch (const UnsupportedError& e) {
        REQUIRE(e.engine() == "dsed");
        REQUIRE(e.device() == "D");
        REQUIRE(e.kind() == "ShockleyDiode");
    }
}

TEST_CASE("netlist and singular errors are PulsimErrors with their std base",
          "[sim][errors]") {
    STATIC_REQUIRE(std::is_base_of_v<std::invalid_argument, NetlistError>);
    STATIC_REQUIRE(std::is_base_of_v<PulsimError, NetlistError>);
    STATIC_REQUIRE(std::is_base_of_v<std::runtime_error, SingularError>);
    STATIC_REQUIRE(std::is_base_of_v<PulsimError, SingularError>);
    const auto circuit = ir::Circuit::from_builder(shockley_buck());
    const std::vector<ir::Tie> bad{{"Rtie", 999, 1e6}};
    try {
        (void)circuit.with_ties(bad);
        FAIL("no refusal");
    } catch (const NetlistError& e) {
        REQUIRE(e.device() == "Rtie");
        REQUIRE(std::string(e.what()).find("999") != std::string::npos);
    }
    // A SimulationAborted built while a SingularError is handled says so;
    // one built for any other reason does not.
    try {
        try {
            throw SingularError("numerically singular");
        } catch (const std::runtime_error& e) {
            throw solver::SimulationAborted(e.what(), {}, 0.5);
        }
    } catch (const solver::SimulationAborted& e) {
        REQUIRE(e.singular());
    }
    REQUIRE_FALSE(solver::SimulationAborted("other", {}, 0.5).singular());
}

TEST_CASE("a singular step aborts as singular through the engine's wrap",
          "[sim][errors]") {
    // Two voltage sources in parallel: every step matrix is singular. With
    // and without the dt-halving retries the abort reports singular().
    builder::CircuitBuilder b;
    b.add_voltage_source("V1", "a", "gnd", 1.0);
    b.add_voltage_source("V2", "a", "gnd", 2.0);
    b.add_resistor("R", "a", "gnd", 1.0);
    const auto circuit = ir::Circuit::from_builder(b);
    for (const Size halvings : {Size{0}, Size{3}}) {
        sim::RunOptions o;
        o.engine = sim::EngineChoice::Pwl;
        o.t_end = 1e-5;
        o.dt = 1e-7;
        o.max_dt_halvings = halvings;
        sim::Simulation s{circuit, o};
        try {
            (void)s.run();
            FAIL("no abort");
        } catch (const solver::SimulationAborted& e) {
            REQUIRE(e.singular());
            REQUIRE(std::string(e.what()).find("singular") != std::string::npos);
        }
    }
}

namespace {

// One rate group (period 8 dt) whose block counts its evaluations.
struct OneGroupGraph {
    blockchain::BlockChain g;
    int evals = 0;
    OneGroupGraph() {
        const int grp = g.add_group(8 * kDt, Real{0}, 0, Real{0});
        g.add([this](blockchain::ChainContext&) { ++evals; });
        g.set_block_group(0, grp);
        g.set_label_time(true);
        g.set_solver_dt(kDt);
    }
};

sim::Simulation graph_sim(const ir::Circuit& circuit, Real t_start) {
    sim::RunOptions o;
    o.engine = sim::EngineChoice::Pwl;
    o.t_start = t_start;
    o.t_end = 64 * kDt;
    o.dt = kDt;
    return sim::Simulation{circuit, o};
}

}  // namespace

TEST_CASE("add_graph_tick: a continued grid catches up one tick per step",
          "[sim][facade][ticks]") {
    // add-unified-event-queue D11 4.: grid k*8dt from 0, the graph's next k =
    // 2, the run from 32 dt. catch_up: k = 2..7 fire (the overdue 2, 3, 4
    // one per step); without it the queue's rule drops 2 and 3: k = 4..7.
    const auto circuit = ir::Circuit::from_builder(shockley_buck());
    for (const bool catch_up : {true, false}) {
        OneGroupGraph gg;
        auto s = graph_sim(circuit, 32 * kDt);
        s.set_switch_fn(gate);
        s.set_step_observer(gg.g.make_step_observer(kDt));
        s.add_graph_tick(gg.g, 1, 8 * kDt, Real{0}, 2, false, catch_up);
        (void)s.run();
        REQUIRE(gg.evals == (catch_up ? 6 : 4));
        REQUIRE(gg.g.group_next_k(1) == 8);   // the queue's index
        REQUIRE_FALSE(gg.g.queue_driven());   // for the run only
    }
}

TEST_CASE("add_graph_tick: the queue-driven flag is reset when the run throws",
          "[sim][facade][ticks]") {
    const auto circuit = ir::Circuit::from_builder(shockley_buck());
    OneGroupGraph gg;
    auto s = graph_sim(circuit, Real{0});
    s.set_switch_fn(gate);
    bool seen_driven = false;
    s.set_step_observer([&](Real t, const Vector& x) {
        seen_driven = seen_driven || gg.g.queue_driven();
        gg.g.observe_fixed_step(t, x, kDt);
        if (t > 20 * kDt) throw std::runtime_error("observer failed");
    });
    s.add_graph_tick(gg.g, 1, 8 * kDt, std::numeric_limits<Real>::quiet_NaN(),
                     std::numeric_limits<std::uint64_t>::max(), false, false);
    REQUIRE_THROWS(s.run());
    REQUIRE(seen_driven);
    REQUIRE_FALSE(gg.g.queue_driven());
}

TEST_CASE("add_graph_tick: snapshot entries are written by slot",
          "[sim][facade][ticks]") {
    // D11 5.: a graph group with slot 0 and a tick with slot 1; a group
    // without a slot carries no entry.
    const auto circuit = ir::Circuit::from_builder(shockley_buck());
    OneGroupGraph a, b;
    auto s = graph_sim(circuit, Real{0});
    s.set_switch_fn(gate);
    s.set_step_observer([&](Real t, const Vector& x) {
        a.g.observe_fixed_step(t, x, kDt);
        b.g.observe_fixed_step(t, x, kDt);
    });
    s.add_tick(16 * kDt, [](Real, const Vector&) {}, Real{0}, false, 1);
    s.add_graph_tick(a.g, 1, 8 * kDt, 3 * kDt, 0, false, false, 0);
    s.add_graph_tick(b.g, 1, 8 * kDt, std::numeric_limits<Real>::quiet_NaN(),
                     std::numeric_limits<std::uint64_t>::max(), false, false);
    const auto res = s.run();
    const auto& snap = res.final_snapshot;
    REQUIRE(snap.tick_origin == std::vector<Real>{3 * kDt, Real{0}});
    // a: 3, 11, .., 59 dt (8 ticks); the tick: 0, 16, 32, 48 dt (4)
    REQUIRE(snap.tick_next_k == std::vector<std::uint64_t>{8, 4});
    REQUIRE(res.control_tick_counts == std::vector<std::uint64_t>{4, 8, 8});
    REQUIRE(a.evals == 8);
    REQUIRE(b.evals == 8);
}
