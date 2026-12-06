// =============================================================================
// Layer 8 — YAML circuit loader unit + integration tests
// =============================================================================

#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>

#include "pulsim/pwl/cache.hpp"
#include "pulsim/pwl/device_pool.hpp"
#include "pulsim/solver/run_transient.hpp"
#include "pulsim/yaml/loader.hpp"

#include <stdexcept>
#include <string>

using namespace pulsim;
using namespace pulsim::pwl;
using namespace pulsim::topology;
using Catch::Approx;

// -----------------------------------------------------------------------------
// Round-trip tests: one per device type
// -----------------------------------------------------------------------------

TEST_CASE("YAML loader: voltage_source round-trip",
          "[v2][layer8][yaml]") {
    const std::string yaml = R"YAML(
circuit:
  devices:
    - type: voltage_source
      name: Vin
      from: n0
      to: gnd
      V: 5.0
)YAML";
    auto loaded = yaml::load_string(yaml);
    REQUIRE(loaded.builder.num_branches() == 1);
    REQUIRE(loaded.builder.pool().kind_of(0) ==
              DevicePool::StoredKind::VoltageSource);
    REQUIRE(loaded.builder.pool()
                .voltage_source_params(0)
                .V == Approx(5.0));
}

TEST_CASE("YAML loader: pwm_voltage_source round-trip",
          "[v2][layer8][yaml]") {
    const std::string yaml = R"YAML(
circuit:
  devices:
    - type: pwm_voltage_source
      name: VPWM
      from: n0
      to: gnd
      v_high: 24.0
      v_low: 0.0
      frequency: 100000.0
      duty: 0.5
)YAML";
    auto loaded = yaml::load_string(yaml);
    REQUIRE(loaded.builder.num_branches() == 1);
    REQUIRE(loaded.builder.pool().kind_of(0) ==
              DevicePool::StoredKind::PWMVoltageSource);
    const auto& p =
        loaded.builder.pool().pwm_voltage_source_params(0);
    REQUIRE(p.v_high == Approx(24.0));
    REQUIRE(p.v_low == Approx(0.0));
    REQUIRE(p.frequency == Approx(100e3));
    REQUIRE(p.duty == Approx(0.5));
    REQUIRE(p.phase == Approx(0.0));   // default
}

TEST_CASE("YAML loader: sine_voltage_source round-trip",
          "[v2][layer8][yaml]") {
    const std::string yaml = R"YAML(
circuit:
  devices:
    - type: sine_voltage_source
      name: Vac
      from: n0
      to: gnd
      v_dc: 0.0
      v_amplitude: 220.0
      frequency: 50.0
      phase: 0.5
)YAML";
    auto loaded = yaml::load_string(yaml);
    REQUIRE(loaded.builder.num_branches() == 1);
    REQUIRE(loaded.builder.pool().kind_of(0) ==
              DevicePool::StoredKind::SineVoltageSource);
    const auto& p =
        loaded.builder.pool().sine_voltage_source_params(0);
    REQUIRE(p.v_dc == Approx(0.0));
    REQUIRE(p.v_amplitude == Approx(220.0));
    REQUIRE(p.frequency == Approx(50.0));
    REQUIRE(p.phase == Approx(0.5));
}

TEST_CASE("YAML loader: mosfet_level1 round-trip",
          "[v2][layer8][yaml]") {
    const std::string yaml = R"YAML(
circuit:
  devices:
    - type: mosfet_level1
      name: M1
      drain: drain
      source: gnd
      gate: vgs
      K: 2.0e-3
      V_T: 1.5
      lambda: 0.04
      kappa: 25.0
)YAML";
    auto loaded = yaml::load_string(yaml);
    // v2.0 (audit C.1): the MOSFET carries its intrinsic
    // body diode, so the device is two branches.
    REQUIRE(loaded.builder.num_branches() == 2);
    REQUIRE(loaded.builder.pool().kind_of(0) ==
              DevicePool::StoredKind::MosfetLevel1);
    const auto& p =
        loaded.builder.pool().mosfet_level1_params(0);
    REQUIRE(p.K == Approx(2e-3));
    REQUIRE(p.V_T == Approx(1.5));
    REQUIRE(p.lambda == Approx(0.04));
    REQUIRE(p.kappa == Approx(25.0));
    // Gate node must be distinct from drain/source.
    REQUIRE(loaded.builder.pool().mosfet_level1_gate_node(0) ==
              loaded.builder.node_id_of("vgs"));
}

TEST_CASE("YAML loader: pulse_voltage_source round-trip",
          "[v2][layer8][yaml]") {
    const std::string yaml = R"YAML(
circuit:
  devices:
    - type: pulse_voltage_source
      name: Vpulse
      from: n0
      to: gnd
      v_initial: 0.0
      v_pulsed: 5.0
      t_start: 1.0e-3
      pulse_width: 2.0e-3
      period: 10.0e-3
)YAML";
    auto loaded = yaml::load_string(yaml);
    REQUIRE(loaded.builder.num_branches() == 1);
    REQUIRE(loaded.builder.pool().kind_of(0) ==
              DevicePool::StoredKind::PulseVoltageSource);
    const auto& p =
        loaded.builder.pool().pulse_voltage_source_params(0);
    REQUIRE(p.v_initial == Approx(0.0));
    REQUIRE(p.v_pulsed == Approx(5.0));
    REQUIRE(p.t_start == Approx(1e-3));
    REQUIRE(p.pulse_width == Approx(2e-3));
    REQUIRE(p.period == Approx(10e-3));
}

TEST_CASE("YAML loader: current_source round-trip",
          "[v2][layer8][yaml]") {
    const std::string yaml = R"YAML(
circuit:
  devices:
    - type: current_source
      name: Ibias
      from: n0
      to: gnd
      I: 0.01
)YAML";
    auto loaded = yaml::load_string(yaml);
    REQUIRE(loaded.builder.num_branches() == 1);
    REQUIRE(loaded.builder.pool().kind_of(0) ==
              DevicePool::StoredKind::CurrentSource);
    REQUIRE(loaded.builder.pool()
                .current_source_params(0)
                .I == Approx(0.01));
}

TEST_CASE("YAML loader: resistor round-trip (R in ohms → G = 1/R)",
          "[v2][layer8][yaml]") {
    const std::string yaml = R"YAML(
circuit:
  devices:
    - type: resistor
      name: R1
      from: a
      to: b
      R: 100.0
)YAML";
    auto loaded = yaml::load_string(yaml);
    REQUIRE(loaded.builder.num_branches() == 1);
    REQUIRE(loaded.builder.pool().kind_of(0) ==
              DevicePool::StoredKind::Resistor);
    REQUIRE(loaded.builder.pool().resistor_params(0).G ==
              Approx(1.0 / 100.0));
}

TEST_CASE("YAML loader: capacitor round-trip",
          "[v2][layer8][yaml]") {
    const std::string yaml = R"YAML(
circuit:
  devices:
    - type: capacitor
      name: C1
      from: a
      to: gnd
      C: 1e-6
)YAML";
    auto loaded = yaml::load_string(yaml);
    REQUIRE(loaded.builder.num_branches() == 1);
    REQUIRE(loaded.builder.pool().kind_of(0) ==
              DevicePool::StoredKind::Capacitor);
    REQUIRE(loaded.builder.pool().capacitor_params(0).C ==
              Approx(1e-6));
}

TEST_CASE("YAML loader: inductor round-trip",
          "[v2][layer8][yaml]") {
    const std::string yaml = R"YAML(
circuit:
  devices:
    - type: inductor
      name: L1
      from: a
      to: b
      L: 100e-6
)YAML";
    auto loaded = yaml::load_string(yaml);
    REQUIRE(loaded.builder.num_branches() == 1);
    REQUIRE(loaded.builder.pool().kind_of(0) ==
              DevicePool::StoredKind::Inductor);
    REQUIRE(loaded.builder.pool().inductor_params(0).L ==
              Approx(100e-6));
}

TEST_CASE("YAML loader: diode round-trip",
          "[v2][layer8][yaml]") {
    const std::string yaml = R"YAML(
circuit:
  devices:
    - type: diode
      name: D1
      anode: a
      cathode: c
      g_on: 1000.0
      g_off: 1e-9
      V_th: 0.7
)YAML";
    auto loaded = yaml::load_string(yaml);
    REQUIRE(loaded.builder.num_branches() == 1);
    REQUIRE(loaded.builder.pool().kind_of(0) ==
              DevicePool::StoredKind::Diode);
}

TEST_CASE("YAML loader: nonlinear_diode round-trip",
          "[v2][layer8][yaml]") {
    const std::string yaml = R"YAML(
circuit:
  devices:
    - type: nonlinear_diode
      name: D2
      anode: a
      cathode: c
      allow_non_passive: true
      V_F0: 0.7
      R_d: 0.01
      G_off: 1e-9
      kappa: 20.0
)YAML";
    auto loaded = yaml::load_string(yaml);
    REQUIRE(loaded.builder.num_branches() == 1);
    REQUIRE(loaded.builder.pool().kind_of(0) ==
              DevicePool::StoredKind::NonlinearDiode);
}

TEST_CASE("YAML loader: retired nonlinear_diode needs the opt-in",
          "[v2][layer8][yaml]") {
    const std::string yaml = R"YAML(
circuit:
  devices:
    - type: nonlinear_diode
      name: D2
      anode: a
      cathode: c
)YAML";
    try {
        (void)yaml::load_string(yaml);
        FAIL("nonlinear_diode without allow_non_passive was accepted");
    } catch (const std::runtime_error& e) {
        const std::string msg = e.what();
        REQUIRE(msg.find("D2") != std::string::npos);
        REQUIRE(msg.find("retired") != std::string::npos);
        REQUIRE(msg.find("allow_non_passive") != std::string::npos);
        REQUIRE(msg.find("add_shockley_diode") != std::string::npos);
    }
}

TEST_CASE("YAML loader: mosfet round-trip",
          "[v2][layer8][yaml]") {
    const std::string yaml = R"YAML(
circuit:
  devices:
    - type: mosfet
      name: Q1
      drain: d
      source: s
      R_on: 2e-3
)YAML";
    auto loaded = yaml::load_string(yaml);
    // v2.0 (audit C.1): the MOSFET carries its intrinsic
    // body diode, so the device is two branches.
    REQUIRE(loaded.builder.num_branches() == 2);
    REQUIRE(loaded.builder.pool().kind_of(0) ==
              DevicePool::StoredKind::Switch);
    REQUIRE(loaded.builder.pool().switch_g_on(0) ==
              Approx(1.0 / 2e-3));
}

TEST_CASE("YAML loader: mosfet_with_body_diode adds 2 branches",
          "[v2][layer8][yaml]") {
    const std::string yaml = R"YAML(
circuit:
  devices:
    - type: mosfet_with_body_diode
      name: Q1
      drain: d
      source: s
)YAML";
    auto loaded = yaml::load_string(yaml);
    REQUIRE(loaded.builder.num_branches() == 2);
    REQUIRE(loaded.builder.pool().kind_of(0) ==
              DevicePool::StoredKind::Switch);
    REQUIRE(loaded.builder.pool().kind_of(1) ==
              DevicePool::StoredKind::Diode);
}

TEST_CASE("YAML loader: igbt round-trip",
          "[v2][layer8][yaml]") {
    const std::string yaml = R"YAML(
circuit:
  devices:
    - type: igbt
      name: T1
      collector: c
      emitter: e
)YAML";
    auto loaded = yaml::load_string(yaml);
    REQUIRE(loaded.builder.num_branches() == 1);
    REQUIRE(loaded.builder.pool().kind_of(0) ==
              DevicePool::StoredKind::Switch);
}

TEST_CASE("YAML loader: transformer round-trip",
          "[v2][layer8][yaml]") {
    const std::string yaml = R"YAML(
circuit:
  devices:
    - type: transformer
      name: T1
      p_from: p+
      p_to: p-
      s_from: s+
      s_to: s-
      L_p: 1e-3
      L_s: 4e-3
      k: 0.95
)YAML";
    auto loaded = yaml::load_string(yaml);
    REQUIRE(loaded.builder.num_branches() == 2);
    REQUIRE(loaded.builder.pool().transformer_couplings()
                .size() == 1);
    REQUIRE(loaded.builder.pool()
                .transformer_couplings()[0]
                .params.k == Approx(0.95));
}

// -----------------------------------------------------------------------------
// simulation: block round-trip
// -----------------------------------------------------------------------------

TEST_CASE("YAML loader: simulation: block populates SimulationOptions",
          "[v2][layer8][yaml]") {
    const std::string yaml = R"YAML(
circuit:
  devices:
    - type: voltage_source
      name: Vin
      from: a
      to: gnd
      V: 5.0
simulation:
  t_start: 0.0
  t_end: 1e-3
  dt: 1e-7
  enable_newton_line_search: true
  enable_newton_lm: false
  max_newton_iterations: 100
)YAML";
    auto loaded = yaml::load_string(yaml);
    REQUIRE(loaded.options.t_start == Approx(0.0));
    REQUIRE(loaded.options.t_end == Approx(1e-3));
    REQUIRE(loaded.options.dt == Approx(1e-7));
    REQUIRE(loaded.options.enable_newton_line_search == true);
    REQUIRE(loaded.options.enable_newton_lm == false);
    REQUIRE(loaded.options.max_newton_iterations ==
              Size{100});
}

// -----------------------------------------------------------------------------
// Error handling
// -----------------------------------------------------------------------------

TEST_CASE("YAML loader: missing R on resistor throws with name",
          "[v2][layer8][yaml][errors]") {
    const std::string yaml = R"YAML(
circuit:
  devices:
    - type: resistor
      name: R_load
      from: a
      to: b
)YAML";
    try {
        (void)yaml::load_string(yaml);
        FAIL("Expected std::runtime_error");
    } catch (const std::runtime_error& e) {
        const std::string what{e.what()};
        REQUIRE(what.find("R_load") != std::string::npos);
        REQUIRE(what.find("'R'") != std::string::npos);
    }
}

TEST_CASE("YAML loader: unknown device type throws with the type name",
          "[v2][layer8][yaml][errors]") {
    const std::string yaml = R"YAML(
circuit:
  devices:
    - type: thyristor_v999
      name: T1
      from: a
      to: b
)YAML";
    try {
        (void)yaml::load_string(yaml);
        FAIL("Expected std::runtime_error");
    } catch (const std::runtime_error& e) {
        const std::string what{e.what()};
        REQUIRE(what.find("thyristor_v999") !=
                  std::string::npos);
    }
}

TEST_CASE("YAML loader: missing top-level circuit: throws",
          "[v2][layer8][yaml][errors]") {
    const std::string yaml = R"YAML(
simulation:
  t_end: 1e-3
)YAML";
    REQUIRE_THROWS_AS(yaml::load_string(yaml),
                       std::runtime_error);
}

// -----------------------------------------------------------------------------
// Integration: YAML-built circuit matches direct builder
// -----------------------------------------------------------------------------

TEST_CASE("YAML-built half-wave rectifier matches direct builder",
          "[v2][layer8][yaml][integration]") {
    const std::string yaml = R"YAML(
circuit:
  devices:
    - type: voltage_source
      name: Vin
      from: n0
      to: gnd
      V: 0.0
    - type: diode
      name: D1
      anode: n0
      cathode: n1
      g_on: 1000.0
      g_off: 1e-9
      V_th: 0.0
    - type: resistor
      name: R_L
      from: n1
      to: gnd
      R: 10.0
)YAML";

    auto loaded = yaml::load_string(yaml);
    REQUIRE(loaded.builder.num_branches() == 3);

    // Build a direct version for comparison.
    builder::CircuitBuilder direct;
    direct.add_voltage_source("Vin", "n0", "gnd", 0.0)
          .add_diode("D1", "n0", "n1", 1000.0, 1e-9, 0.0)
          .add_resistor("R_L", "n1", "gnd", 10.0);

    REQUIRE(direct.num_branches() ==
              loaded.builder.num_branches());

    // Topology equivalence: same nodes, same per-branch
    // kinds.
    REQUIRE(direct.graph().num_nodes() ==
              loaded.builder.graph().num_nodes());
    for (Index b = 0;
         b < direct.graph().num_branches(); ++b) {
        REQUIRE(direct.pool().kind_of(b) ==
                  loaded.builder.pool().kind_of(b));
    }
}

TEST_CASE("YAML-built V_dc + R: DC solve gives v_node = V_dc",
          "[v2][layer8][yaml][integration]") {
    const std::string yaml = R"YAML(
circuit:
  devices:
    - type: voltage_source
      name: Vin
      from: n0
      to: gnd
      V: 5.0
    - type: resistor
      name: R1
      from: n0
      to: gnd
      R: 1.0
)YAML";
    auto loaded = yaml::load_string(yaml);

    PwlStateSpaceCache cache(
        loaded.builder.graph(), loaded.builder.pool());
    cache.build();
    const auto& seg = cache.lookup(SwitchStateMask(0));

    Vector x = Vector::Zero(seg.state_size);
    Vector b_extra = Vector::Zero(seg.state_size);
    cache.solve(SwitchStateMask(0), b_extra, x);

    REQUIRE(x[0] == Approx(5.0).margin(1e-9));
}

TEST_CASE("YAML loader: malformed YAML throws cleanly",
          "[v2][layer8][yaml][errors]") {
    const std::string yaml = "this is :: not :: valid::: yaml";
    REQUIRE_THROWS_AS(yaml::load_string(yaml),
                       std::runtime_error);
}

TEST_CASE("YAML loader: simulation.store_every is honoured, not ignored",
          "[v2][layer8][yaml][store_every]") {
    // Phase-1 audit: the loader accepts unknown keys, so an
    // unparsed option vanishes without a word — a user who wrote
    // `store_every: 50` to cap a long run's memory would get a
    // full-rate trace and no warning. That is the exact silent-drop
    // pattern Phase 0 eliminated elsewhere.
    const std::string yaml = R"YAML(
circuit:
  devices:
    - type: voltage_source
      name: Vin
      from: n0
      to: gnd
      V: 5.0
simulation:
  t_start: 0.0
  t_end: 1.0e-4
  dt: 1.0e-6
  store_every: 10
)YAML";
    auto loaded = yaml::load_string(yaml);
    REQUIRE(loaded.options.store_every == 10);
    REQUIRE(loaded.options.expected_step_count() == 101);
    REQUIRE(loaded.options.expected_sample_count() == 11);

    // Omitted -> every step, exactly as before.
    const std::string plain = R"YAML(
circuit:
  devices:
    - type: voltage_source
      name: Vin
      from: n0
      to: gnd
      V: 5.0
simulation:
  t_start: 0.0
  t_end: 1.0e-4
  dt: 1.0e-6
)YAML";
    auto d = yaml::load_string(plain);
    REQUIRE(d.options.store_every == 1);
    REQUIRE(d.options.expected_sample_count() ==
             d.options.expected_step_count());

    // 0 would record nothing — reject rather than accept silently.
    const std::string zero = R"YAML(
circuit:
  devices:
    - type: voltage_source
      name: Vin
      from: n0
      to: gnd
      V: 5.0
simulation:
  t_start: 0.0
  t_end: 1.0e-4
  dt: 1.0e-6
  store_every: 0
)YAML";
    REQUIRE_THROWS_AS(yaml::load_string(zero), std::invalid_argument);
}

// -----------------------------------------------------------------------------
// Key checks (2.0.x): a misplaced key is refused, an unknown one warned.
// Before, 9 shipped examples indented `simulation:` under `circuit:` and
// loaded with t_end = dt = 0 and no diagnostic.
// -----------------------------------------------------------------------------

namespace {

const std::string kRcDevices = R"YAML(
  devices:
    - {type: voltage_source, name: V1, from: a, to: gnd, V: 5.0}
    - {type: resistor,       name: R1, from: a, to: b,   R: 1.0e3}
    - {type: capacitor,      name: C1, from: b, to: gnd, C: 1.0e-6}
)YAML";

std::string load_error(const std::string& yaml_text) {
    try {
        (void)yaml::load_string(yaml_text);
    } catch (const std::runtime_error& e) {
        return e.what();
    }
    return {};
}

}  // namespace

TEST_CASE("YAML loader: simulation: nested under circuit: is refused",
          "[v2][layer8][yaml][errors][keys]") {
    const std::string msg = load_error(
        "circuit:" + kRcDevices +
        "  simulation:\n    t_end: 1.0e-3\n    dt: 1.0e-6\n");
    REQUIRE(msg.find("nested under 'circuit:'") != std::string::npos);
    REQUIRE(msg.find("TOP-LEVEL") != std::string::npos);
}

TEST_CASE("YAML loader: unknown top-level and circuit: keys are warnings",
          "[v2][layer8][yaml][keys]") {
    const auto top = yaml::load_string(
        "circuit:" + kRcDevices + "simulaton:\n  t_end: 1.0e-3\n");
    REQUIRE(top.warnings.size() == 1);
    REQUIRE(top.warnings[0].find("unknown top-level key 'simulaton'")
            != std::string::npos);
    REQUIRE_FALSE(top.has_simulation);   // the typo'd block was not read
    const auto circ = yaml::load_string(
        "circuit:" + kRcDevices + "  name: rc\n");
    REQUIRE(circ.warnings.size() == 1);
    REQUIRE(circ.warnings[0].find("unknown circuit: key 'name'")
            != std::string::npos);
}

TEST_CASE("YAML loader: a v1 netlist is refused by name",
          "[v2][layer8][yaml][errors][keys]") {
    const std::string msg = load_error(R"YAML(
schema: pulsim-v1
version: 1
simulation: {tstop: 1.0e-3, dt: 1.0e-6}
components:
  - {type: resistor, name: R1, nodes: [a, 0], value: 1.0}
)YAML");
    REQUIRE(msg.find("pulsim v1 netlist") != std::string::npos);
}

TEST_CASE("YAML loader: an empty simulation: block is refused",
          "[v2][layer8][yaml][errors][keys]") {
    REQUIRE(load_error("circuit:" + kRcDevices + "simulation:\n")
                .find("'simulation:' must be a map") != std::string::npos);
}

TEST_CASE("YAML loader: unknown simulation keys are warnings, not errors",
          "[v2][layer8][yaml][keys]") {
    const auto lc = yaml::load_string(
        "circuit:" + kRcDevices +
        "simulation:\n  tstop: 1.0e-3\n  dt: 1.0e-6\n  foo: 2\n");
    REQUIRE(lc.has_simulation);
    REQUIRE(lc.options.t_end == 0.0);          // tstop is not t_end
    REQUIRE(lc.options.dt == Approx(1.0e-6));
    REQUIRE(lc.warnings.size() == 2);
    REQUIRE(lc.warnings[0].find("'t_end'") != std::string::npos);
    REQUIRE(lc.warnings[1].find("simulation.foo") != std::string::npos);
}

TEST_CASE("YAML loader: source and has_simulation record provenance",
          "[v2][layer8][yaml][keys]") {
    const auto none = yaml::load_string("circuit:" + kRcDevices);
    REQUIRE(none.source == "<string>");
    REQUIRE_FALSE(none.has_simulation);
    REQUIRE(none.options.t_end == 0.0);
    REQUIRE(none.warnings.empty());
    const auto with = yaml::load_string(
        "circuit:" + kRcDevices + "simulation: {t_end: 1.0e-3, dt: 1.0e-6}\n");
    REQUIRE(with.has_simulation);
    REQUIRE(with.options.t_end == Approx(1.0e-3));
}

TEST_CASE("YAML loader: capacitor/inductor parasitics and dc_machine",
          "[v2][layer8][yaml][passives][machines]") {
    const auto lc = yaml::load_string(R"YAML(
circuit:
  devices:
    - {type: voltage_source, name: V, from: a, to: gnd, V: 10.0}
    - {type: capacitor, name: C1, from: a, to: gnd, C: 1.0e-6, esr: 0.05, esl: 1.0e-9}
    - {type: inductor, name: L1, from: a, to: b, L: 1.0e-4, esr: 0.1, c_par: 1.0e-11}
    - {type: resistor, name: R, from: b, to: gnd, R: 1.0}
    - {type: dc_machine, name: M, a_pos: a, a_neg: gnd, omega_node: w,
       R_a: 0.5, L_a: 1.0e-3, K: 0.1, J: 1.0e-5, T_load: 0.2}
)YAML");
    const auto& b = lc.builder;
    for (const char* n : {"C1.esr", "C1.esl", "C1", "L1.esr", "L1",
                          "L1.cpar", "M.ra", "M.la", "M.em", "M.j",
                          "M.tl"}) {
        INFO(n);
        REQUIRE_NOTHROW(b.branch_id_of(n));
    }
    REQUIRE_THROWS(b.branch_id_of("M.b"));     // B = 0 adds nothing

    // Zero parasitics add nothing.
    const auto plain = yaml::load_string(
        "circuit:\n  devices:\n"
        "    - {type: capacitor, name: C, from: a, to: gnd, C: 1.0e-6, esr: 0.0}\n");
    REQUIRE(plain.builder.graph().num_branches() == 1);

    REQUIRE(load_error("circuit:\n  devices:\n"
                       "    - {type: capacitor, name: C9, from: a, to: gnd, "
                       "C: 1.0e-6, esr: -1.0}\n")
                .find("capacitor 'C9': esr") != std::string::npos);
    REQUIRE(load_error("circuit:\n  devices:\n"
                       "    - {type: inductor, name: L9, from: a, to: gnd, "
                       "L: 1.0e-6, rac: [1, 2]}\n")
                .find("inductor 'L9': rac must be a map") != std::string::npos);
    REQUIRE(load_error("circuit:\n  devices:\n"
                       "    - {type: dc_machine, name: M9, a_pos: a, a_neg: gnd, "
                       "omega_node: w, L_a: 1.0e-3, K: 0.0, J: 1.0e-5}\n")
                .find("dc_machine 'M9': K") != std::string::npos);
}

TEST_CASE("YAML loader: position hints on power_mosfet, nonlinear_capacitor, and registry kinds",
          "[v2][layer8][yaml][schematic]") {
    const auto lc = yaml::load_string(R"YAML(
circuit:
  devices:
    - type: power_mosfet
      name: Q1
      drain: vbus
      source: sw
      gate: g
      K: 2.0
      V_T: 3.0
      C_gs: 1.0e-9
      position: { layer: 1, slot: 0 }
    - type: nonlinear_capacitor
      name: Cnl
      from: sw
      to: gnd
      law: { law: junction, C0: 1.0e-9, V0: 0.7 }
      position: { layer: 2, slot: 1 }
    - type: shockley_diode
      name: D1
      pins: [gnd, sw]
      I_S: 1.0e-12
      n: 1.0
      V_T: 0.025852
      G_min: 1.0e-12
      BV: 0.0
      position: { x: 42.5, y: 84.0 }
)YAML");
    REQUIRE(lc.warnings.empty());
    const auto& hints = lc.builder.component_position_hints();
    REQUIRE(hints.size() == 3);
    REQUIRE(hints.at("Q1").layer == 1);
    REQUIRE(hints.at("Q1").slot == 0);
    REQUIRE(hints.at("Cnl").layer == 2);
    REQUIRE(hints.at("Cnl").slot == 1);
    REQUIRE(hints.at("D1").x == Approx(42.5));
    REQUIRE(hints.at("D1").y == Approx(84.0));

    REQUIRE(load_error("circuit:\n  devices:\n"
                       "    - {type: resistor, name: R1, from: a, to: gnd, R: 10.0, "
                       "position: {layer: [1]}}\n")
                .find("position.layer") != std::string::npos);
    REQUIRE(load_error("circuit:\n  devices:\n"
                       "    - {type: resistor, name: R1, from: a, to: gnd, R: 10.0, "
                       "position: {x: bad}}\n")
                .find("position.x") != std::string::npos);
}
