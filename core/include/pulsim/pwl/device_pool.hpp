#pragma once

// =============================================================================
// Pulsim — Layer 4: DevicePool (branch_id → params registry)
// =============================================================================
//
// `pulsim-v2-pwl-state-space-cache` Phase 1.
//
// Layer 1's `Graph` knows each branch's topological `kind` but NOT
// its parameters. This pool bridges that gap: it maps a branch_id
// to the (kind, parameters) tuple the stampers need.
//
// V0 supports three kinds: Resistor, VoltageSource, Switch. Adding
// new device types (Capacitor, Inductor, MOSFET, …) is one new
// `add_*` method + one new `StoredKind` variant + one Layer 4
// dispatch arm in `assemble_segment`.

#include "pulsim/models/capacitor.hpp"
#include "pulsim/models/ideal_diode.hpp"
#include "pulsim/models/igbt_level1.hpp"
#include "pulsim/models/inductor.hpp"
#include "pulsim/models/mosfet_level1.hpp"
#include "pulsim/models/ideal_transformer.hpp"
#include "pulsim/models/transmission_line.hpp"
#include "pulsim/models/multi_winding_transformer.hpp"
#include "pulsim/models/nonlinear_capacitor.hpp"
#include "pulsim/models/lauritzen_diode.hpp"
#include "pulsim/models/pmsm_mna.hpp"
#include "pulsim/models/induction_machine_mna.hpp"
#include "pulsim/models/shockley_diode.hpp"
#include "pulsim/models/magnetic_loss.hpp"
#include "pulsim/models/saturable_inductor.hpp"
#include "pulsim/models/resistor.hpp"
#include "pulsim/models/current_source.hpp"
#include "pulsim/models/pulse_voltage_source.hpp"
#include "pulsim/models/pwm_voltage_source.hpp"
#include "pulsim/models/sine_voltage_source.hpp"
#include "pulsim/models/switched_diode.hpp"
#include "pulsim/models/transformer.hpp"
#include "pulsim/models/vcvs.hpp"
#include "pulsim/models/controlled_sources.hpp"
#include "pulsim/models/voltage_source.hpp"
#include "pulsim/numeric/dictionary.hpp"
#include "pulsim/numeric/types.hpp"
#include "pulsim/thermal/device_losses.hpp"
#include "pulsim/topology/graph.hpp"

#include <algorithm>
#include <array>
#include <format>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <string_view>
#include <variant>
#include <memory>
#include "pulsim/xdev/host.hpp"
#include <vector>

namespace pulsim::pwl {

/// The transient drivers (and the kernel AC sweep) a device kind can
/// declare support for. Names: `engine_name`.
enum class Engine : std::uint8_t { FixedTrap, TrBdf2, Dsed, Bdf1, AcSweep };
inline constexpr std::array<std::string_view, 5> kEngineNames{
    "pwl", "trbdf2", "dsed", "bdf1", "ac_sweep"};
[[nodiscard]] constexpr std::string_view engine_name(Engine e) noexcept {
    return kEngineNames[static_cast<std::size_t>(e)];
}
[[nodiscard]] constexpr std::uint8_t engine_bit(Engine e) noexcept {
    return static_cast<std::uint8_t>(1u << static_cast<unsigned>(e));
}
inline constexpr std::uint8_t kAllEngines = 0x1F;
inline constexpr std::uint8_t kNewtonEngines =
    engine_bit(Engine::FixedTrap) | engine_bit(Engine::TrBdf2);

/// How a device kind enters the solve.
/// `LinearDelay` (add-realistic-passives D18): a linear stamp in the cached
/// matrix plus a source term that reads the device's committed past (the
/// Bergeron line); not Newton, so the circuit stays on the cached LU.
enum class SolveClass : std::uint8_t {
    Linear, Source, Switch, PwlDiode, NewtonStatic, NewtonStateful,
    LinearDelay };
inline constexpr std::array<std::string_view, 7> kSolveClassNames{
    "Linear", "Source", "Switch", "PwlDiode", "NewtonStatic",
    "NewtonStateful", "LinearDelay"};

/// One row of `kKindCaps` (defined after `DevicePool`).
struct KindCaps {
    std::string_view name;
    SolveClass       cls;
    std::uint8_t     engines;  // bit per Engine
    [[nodiscard]] constexpr bool supports(Engine e) const noexcept {
        return (engines & engine_bit(e)) != 0;
    }
    [[nodiscard]] constexpr bool newton() const noexcept {
        return cls == SolveClass::NewtonStatic
            || cls == SolveClass::NewtonStateful;
    }
};

class DevicePool {
public:
    // The enum values MUST match the order of alternatives in
    // `Entry` so that `Entry::index()` casts directly to
    // `StoredKind`.
    enum class StoredKind {
        Resistor          = 0,
        VoltageSource     = 1,
        Switch            = 2,
        Capacitor         = 3,  // trap companion (Layer 4 V1)
        Inductor          = 4,  // trap companion (Layer 4 V1)
        Diode             = 5,  // SwitchedDiode (Layer 5 V2)
        NonlinearDiode    = 6,  // models::IdealDiode (Newton, Layer 4 V3)
        CurrentSource     = 7,  // Layer 2 V3 (no branch-current unknown)
        PWMVoltageSource  = 8,  // Layer 2 V4 (time-varying voltage source)
        SineVoltageSource = 9,  // Layer 2 V11 (AC voltage source)
        PulseVoltageSource = 10, // Layer 2 V12 (pulse / step source)
        MosfetLevel1      = 11, // Layer 2 V13 (SH1 nonlinear MOSFET)
        IgbtLevel1        = 12, // Layer 2 V14 (linear-conduction IGBT)
        VCVS              = 13, // Layer 2 V15 (voltage-controlled voltage source)
        SaturableInductor = 14, // Layer 2 V17 (nonlinear L(i) inductor)
        NonlinearCapacitor = 15, // Phase 4 C.1 (charge-based Coss)
        ShockleyDiode      = 16, // Phase 4 C.1 (exponential junction)
        LauritzenDiode     = 17, // Phase 4 C.1 (reverse recovery)
        PmsmMna            = 18, // Phase 4 C.3 (MNA-native PMSM)
        IdealTransformer   = 19, // Phase 4 C.4 (v_s = n v_p, i_p = -n i_s)
        // add-controlled-source-set (models/controlled_sources.hpp)
        VCCS               = 20, // i = g_m·v_c, no extra unknown
        CCCS               = 21, // i = β·i_c, no extra unknown
        CCVS               = 22, // v = r_m·i_c, own branch unknown
        Gyrator            = 23, // i_1 = g·v_2, i_2 = −g·v_1
        SineCurrentSource  = 24, // overlaid on the node rows
        PulseCurrentSource = 25, // overlaid on the node rows
        PwlCurrentSource   = 26, // overlaid on the node rows
        // add-mna-native-machines group 2 (stator branches of the machine)
        InductionMachineMna = 27,
        // add-external-device-abi: a law from a loaded model library
        ExternalDevice     = 28,
        // add-permeance-magnetic-domain 4.2: the excess-loss law seen
        // through a unit winding (i = c·v/(v²+ε²)^¼, models/magnetic_loss.hpp)
        ExcessLoss         = 29,
        // add-realistic-passives section 5 (D18): one port of a lossless
        // Bergeron line; the line is two such branches (models/transmission_line.hpp)
        TransmissionLine   = 30,
    };

    /// The two port branches of one transmission line (port a, port b).
    struct LinePair {
        Index a;
        Index b;
    };

    /// One external device (add-external-device-abi): the checked model
    /// instance, its pin nodes and the branches that carry its internal
    /// unknowns. Every branch of the device holds this same entry.
    struct ExternalDeviceParams {
        std::shared_ptr<const xdev::Instance> inst;
        std::vector<Index> pins;       ///< node index per pin
        std::vector<Index> branches;   ///< [0] = the device's branch; one per internal unknown
        bool record = false;           ///< its readings are traced in a run (res.device_output)
    };

    struct SwitchParams {
        Real g_on;
        Real g_off;
    };

    // -------- Add methods ---------------------------------------------------

    void add_resistor(Index branch_id, models::Resistor::Params p) {
        entries_[branch_id] = Entry{p};
    }

    void add_voltage_source(Index branch_id,
                             models::VoltageSource::Params p) {
        entries_[branch_id] = Entry{p};
        // Assign the branch-current row id now: it lives at
        // num_nodes + (count of sources so far).
        source_branch_var_id_[branch_id] =
            static_cast<Index>(num_sources_++);
    }

    void add_switch(Index branch_id, Real g_on, Real g_off) {
        entries_[branch_id] = Entry{SwitchParams{g_on, g_off}};
    }

    // Dynamic devices — see models/{capacitor,inductor}.hpp for the
    // trap-companion math. Both register with Layer 4 V1 as
    // `kind == PassiveLinear` branches; assemble dispatches on the
    // pool's `StoredKind`.
    void add_capacitor(Index branch_id,
                        models::Capacitor::Params p) {
        entries_[branch_id] = Entry{p};
    }

    void add_inductor(Index branch_id,
                       models::Inductor::Params p) {
        entries_[branch_id] = Entry{p};
        // Inductors add a branch-current unknown (analogous to
        // voltage sources). The relative offset is "this inductor's
        // position among inductors". The absolute state-vector
        // index = num_nodes + num_sources + relative_offset.
        inductor_branch_var_id_[branch_id] =
            static_cast<Index>(num_inductors_++);
    }

    /// Register a SwitchedDiode. The branch MUST have been added
    /// to the graph with `BranchKind::Switch` (the diode IS a
    /// switch from the topology's perspective). Default V_th = 0
    /// for a perfectly ideal diode; pass 0.7 for a Si-behavioral
    /// model. `V_f` is the PSIM-style forward drop while ON.
    void add_diode(Index branch_id, Real g_on, Real g_off,
                    Real V_th = Real{0}, Real V_f = Real{0}) {
        entries_[branch_id] = Entry{models::SwitchedDiode::Params{
            .g_on = g_on, .g_off = g_off, .V_th = V_th, .V_f = V_f}};
        diode_branches_.push_back(branch_id);
    }

    /// add-pwl-igbt-and-thyristor: a SwitchedDiode whose conduction also
    /// needs the gate bit of the user's mask at its switch index (IGBT /
    /// GTO: `Held`; thyristor: `Latching`, holding current `I_H`).
    void add_gated_diode(Index branch_id, Real g_on, Real g_off, Real V_th,
                         Real V_f, models::SwitchedDiode::Gate gate,
                         Real I_H = Real{0}) {
        add_diode(branch_id, g_on, g_off, V_th, V_f);
        auto& p = std::get<models::SwitchedDiode::Params>(entries_[branch_id]);
        p.gate = gate;
        p.I_H = I_H;
        ++num_gated_;
    }
    [[nodiscard]] Size num_gated_diodes() const noexcept { return num_gated_; }

    /// Register a smooth-blend nonlinear diode (the Shockley-
    /// flavoured `models::IdealDiode`). The branch MUST have been
    /// added with `BranchKind::Nonlinear`. Layer 4 V3's Newton
    /// loop stamps it per iteration via `refresh_smooth_diodes`.
    void add_nonlinear_diode(Index branch_id,
                              models::IdealDiode::Params p) {
        entries_[branch_id] = Entry{p};
    }

    /// Register an exponential (Shockley) junction — Phase 4 C.1.
    void add_shockley_diode(Index branch_id,
                             models::ShockleyDiode::Params p) {
        entries_[branch_id] = Entry{p};
    }

    /// Register an excess-loss conductance (add-permeance-magnetic-domain
    /// 4.2). The branch MUST be `BranchKind::Nonlinear`.
    void add_excess_loss(Index branch_id, models::ExcessLoss::Params p) {
        models::ExcessLoss::validate(p);
        entries_[branch_id] = Entry{p};
        ++num_excess_loss_;
    }
    /// Register a lossless transmission line (add-realistic-passives
    /// D18): `branch_a` / `branch_b` are its two ports, both
    /// `BranchKind::Source`, each with its own current unknown.
    void add_transmission_line(Index branch_a, Index branch_b,
                               models::TransmissionLine::Params p) {
        models::TransmissionLine::validate(p);
        for (const Index b : {branch_a, branch_b}) {
            entries_[b] = Entry{p};
            source_branch_var_id_[b] = static_cast<Index>(num_sources_++);
        }
        line_pairs_.push_back({branch_a, branch_b});
    }
    [[nodiscard]] std::span<const LinePair> line_pairs() const noexcept {
        return line_pairs_;
    }
    /// The other port of the line `branch_id` belongs to.
    [[nodiscard]] Index line_partner(Index branch_id) const {
        for (const auto& lp : line_pairs_) {
            if (lp.a == branch_id) return lp.b;
            if (lp.b == branch_id) return lp.a;
        }
        throw std::out_of_range(std::format(
            "DevicePool::line_partner: branch {} is not a TransmissionLine port",
            branch_id));
    }
    /// True for port b (the second branch of its line).
    [[nodiscard]] bool is_line_port_b(Index branch_id) const noexcept {
        for (const auto& lp : line_pairs_) {
            if (lp.b == branch_id) return true;
        }
        return false;
    }

    /// How many excess-loss branches were added: the hand stamp skips its
    /// pass on 0 (no per-iteration branch walk where the kind is absent).
    [[nodiscard]] Size num_excess_loss() const noexcept { return num_excess_loss_; }

    /// Register a Lauritzen-Mattsson diode — Phase 4 C.1. Unlike
    /// every other diode it carries STATE (the stored charge), so
    /// it needs `LauritzenDiodeHistory` alongside the pool, and
    /// the branch list below is what that history iterates.
    void add_lauritzen_diode(Index branch_id,
                              models::LauritzenDiode::Params p) {
        models::LauritzenDiode::validate(p);
        entries_[branch_id] = Entry{p};
        lauritzen_diode_branches_.push_back(branch_id);
    }

    [[nodiscard]] const models::LauritzenDiode::Params&
    lauritzen_diode_params(Index branch_id) const {
        return require_params_<models::LauritzenDiode::Params>(
            branch_id, "lauritzen_diode_params",
            "a LauritzenDiode");
    }

    [[nodiscard]] const std::vector<Index>&
    lauritzen_diode_branches() const noexcept {
        return lauritzen_diode_branches_;
    }

    /// One MNA-native PMSM: three stator branches (a, b, c → neutral)
    /// plus the two mechanical nodes. Phase 4 C.3.
    struct PmsmMnaMachine {
        std::array<Index, 3> branch_id{};
        Index omega_node = -1;
        Index theta_node = -1;
        models::PmsmMna::Params params;
        /// Mechanical initial conditions: the DC operating point holds the
        /// speed and angle nodes here (add-mna-native-machines 3.5).
        Real omega0 = 0;
        Real theta0 = 0;
    };

    /// Register an MNA-native PMSM. Each phase branch MUST be
    /// `BranchKind::Nonlinear` in the graph (assemble skips it) and
    /// gets a branch-current unknown in the inductor numbering,
    /// exactly like the saturable inductor, so `result.i()` and
    /// every current-reading helper find it without special cases.
    /// The stamp lives in `refresh_pmsm_mna`; the state in
    /// `PmsmMnaHistory`.
    void add_pmsm_mna(const std::array<Index, 3>& branch_ids,
                      Index omega_node, Index theta_node,
                      models::PmsmMna::Params p, Real omega0 = 0,
                      Real theta0 = 0) {
        models::PmsmMna::validate(p);
        for (const Index b : branch_ids) {
            entries_[b] = Entry{p};
            inductor_branch_var_id_[b] =
                static_cast<Index>(num_inductors_++);
        }
        pmsm_mna_machines_.push_back(
            PmsmMnaMachine{branch_ids, omega_node, theta_node, p, omega0,
                           theta0});
    }

    [[nodiscard]] const std::vector<PmsmMnaMachine>&
    pmsm_mna_machines() const noexcept {
        return pmsm_mna_machines_;
    }

    /// One MNA-native induction machine: three stator branches
    /// (a, b, c → neutral), the speed node and the two rotor-flux
    /// nodes (λ_rα, λ_rβ as node voltages, 1 F each). The stamp is
    /// in `refresh_pmsm_mna`, the state in `PmsmMnaHistory` (one
    /// machine history for both families).
    struct InductionMachine {
        std::array<Index, 3> branch_id{};
        Index omega_node = -1;
        std::array<Index, 2> rotor_node{-1, -1};
        models::InductionMachineMna::Params params;
        Real omega0 = 0;   //!< the DC operating point holds the speed here
    };
    void add_induction_machine_mna(const std::array<Index, 3>& branch_ids,
                                   Index omega_node,
                                   const std::array<Index, 2>& rotor_nodes,
                                   models::InductionMachineMna::Params p,
                                   Real omega0 = 0) {
        models::InductionMachineMna::validate(p);
        for (const Index b : branch_ids) {
            entries_[b] = Entry{p};
            inductor_branch_var_id_[b] =
                static_cast<Index>(num_inductors_++);
        }
        induction_machines_.push_back(
            InductionMachine{branch_ids, omega_node, rotor_nodes, p, omega0});
    }
    [[nodiscard]] const std::vector<InductionMachine>&
    induction_machines() const noexcept {
        return induction_machines_;
    }

    [[nodiscard]] const models::PmsmMna::Params&
    pmsm_mna_params(Index branch_id) const {
        return require_params_<models::PmsmMna::Params>(
            branch_id, "pmsm_mna_params", "a PmsmMna phase branch");
    }

    /// Register a constant DC current source (Layer 2 V3).
    /// Unlike VoltageSource, CurrentSource does NOT add a
    /// branch-current unknown — the current is fixed at I,
    /// so it only contributes to the b_constant KCL terms.
    /// The branch MUST be added with `BranchKind::Source`
    /// in the graph (same as VoltageSource); assemble.hpp
    /// dispatches on the pool's StoredKind.
    void add_current_source(Index branch_id,
                              models::CurrentSource::Params p) {
        entries_[branch_id] = Entry{p};
    }

    /// Register a PWM voltage source (Layer 2 V4).
    /// Structurally identical to a VoltageSource (uses the
    /// same branch-var bookkeeping); the time-varying value
    /// is overlaid on `b_extra` at runtime by
    /// `run_transient`'s built-in PWM pass.
    /// The branch MUST be added with `BranchKind::Source`
    /// in the graph; assemble.hpp dispatches on the pool's
    /// StoredKind and stamps it like a 0V baseline source.
    void add_pwm_voltage_source(
        Index branch_id,
        models::PWMVoltageSource::Params p) {
        entries_[branch_id] = Entry{p};
        // PWM sources DO add a branch-current unknown
        // (just like VoltageSource), and they live in the
        // same `i_src` row layout.
        source_branch_var_id_[branch_id] =
            static_cast<Index>(num_sources_++);
    }

    /// Register a sinusoidal AC voltage source (Layer 2 V11).
    /// Structurally identical to a VoltageSource — the time-
    /// varying sine value is overlaid via `b_extra` at
    /// runtime by `run_transient`'s built-in AC pass. The
    /// branch MUST be added with `BranchKind::Source` in
    /// the graph; assemble.hpp dispatches on StoredKind and
    /// stamps it as a 0 V baseline source.
    void add_sine_voltage_source(
        Index branch_id,
        models::SineVoltageSource::Params p) {
        entries_[branch_id] = Entry{p};
        source_branch_var_id_[branch_id] =
            static_cast<Index>(num_sources_++);
    }

    /// Register a pulse / step voltage source (Layer 2 V12).
    /// Same architectural pattern as PWM/Sine: V=0 baseline
    /// + b_extra overlay at runtime.
    void add_pulse_voltage_source(
        Index branch_id,
        models::PulseVoltageSource::Params p) {
        entries_[branch_id] = Entry{p};
        source_branch_var_id_[branch_id] =
            static_cast<Index>(num_sources_++);
    }

    /// Register a 3-terminal SH1 MOSFET (Layer 2 V13). The
    /// `branch_id` is the drain→source `BranchKind::Nonlinear`
    /// branch; `gate_node_id` is the gate's node index in the
    /// graph (looked up by `read_node_voltage` during the
    /// Newton refresh). Layer 4 V13's
    /// `refresh_mosfets_level1` stamps the 6 Jacobian entries
    /// per device per Newton iteration.
    void add_mosfet_level1(
        Index branch_id, Index gate_node_id,
        models::MosfetLevel1::Params p) {
        entries_[branch_id] = Entry{p};
        mosfet_level1_gate_node_id_[branch_id] = gate_node_id;
    }

    [[nodiscard]] Index
    mosfet_level1_gate_node(Index branch_id) const {
        const auto it =
            mosfet_level1_gate_node_id_.find(branch_id);
        if (it == mosfet_level1_gate_node_id_.end()) {
            throw std::out_of_range(std::format(
                "DevicePool::mosfet_level1_gate_node: "
                "branch {} is not a MosfetLevel1",
                branch_id));
        }
        return it->second;
    }

    /// Register a 4-terminal VCVS (Layer 2 V15).
    /// `branch_id` is the output branch (out_pos→out_neg);
    /// `in_pos_node` and `in_neg_node` are the sense-input
    /// node indices. Adds a branch-current unknown like a
    /// regular VoltageSource. Stamped LINEARLY by assemble —
    /// no Newton refresh needed.
    void add_vcvs(
        Index branch_id, Index in_pos_node,
        Index in_neg_node,
        models::VCVS::Params p) {
        entries_[branch_id] = Entry{p};
        source_branch_var_id_[branch_id] =
            static_cast<Index>(num_sources_++);
        vcvs_input_nodes_[branch_id] =
            std::pair<Index, Index>{in_pos_node, in_neg_node};
    }

    /// Register an ideal transformer (Phase 4 C.4). `branch_id` is
    /// the SECONDARY branch (Source kind, own current unknown, like
    /// a VCVS); the primary terminals are node references that
    /// receive the reflected current −n·i_s.
    void add_ideal_transformer(
        Index branch_id, Index p_from_node, Index p_to_node,
        models::IdealTransformer::Params p) {
        entries_[branch_id] = Entry{p};
        source_branch_var_id_[branch_id] =
            static_cast<Index>(num_sources_++);
        ideal_transformer_primary_nodes_[branch_id] =
            std::pair<Index, Index>{p_from_node, p_to_node};
    }

    [[nodiscard]] std::pair<Index, Index>
    ideal_transformer_primary_nodes(Index branch_id) const {
        const auto it = ideal_transformer_primary_nodes_.find(branch_id);
        if (it == ideal_transformer_primary_nodes_.end()) {
            throw std::out_of_range(std::format(
                "DevicePool::ideal_transformer_primary_nodes: branch {} "
                "is not an IdealTransformer", branch_id));
        }
        return it->second;
    }

    [[nodiscard]] std::pair<Index, Index>
    vcvs_input_nodes(Index branch_id) const {
        const auto it = vcvs_input_nodes_.find(branch_id);
        if (it == vcvs_input_nodes_.end()) {
            throw std::out_of_range(std::format(
                "DevicePool::vcvs_input_nodes: branch {} is not a VCVS",
                branch_id));
        }
        return it->second;
    }

    /// Register a SaturableInductor (V17). Like a regular
    /// inductor, it adds a branch-current unknown to the
    /// state vector (numbered in the same `num_inductors_`
    /// sequence). The branch MUST be added with
    /// `BranchKind::Nonlinear` in the graph — assemble skips
    /// it, and `pwl::stamp_saturable_inductor` stamps the
    /// nonlinear flux-rule constraint per Newton iteration —
    /// λ(i_new) − λ_old, not L(i_new)·Δi.
    /// Register an external device whose branches the builder created
    /// (`p.branches`, all `BranchKind::Nonlinear`). Branch k ≥ 0 carries
    /// internal unknown k on the inductor numbering (a device without
    /// internal unknowns has one branch and no unknown).
    void add_external_device(ExternalDeviceParams p) {
        const std::size_t ni = p.inst->model().d().n_internal;
        for (std::size_t k = 0; k < p.branches.size(); ++k) {
            entries_[p.branches[k]] = Entry{p};
            if (k < ni) {
                inductor_branch_var_id_[p.branches[k]] =
                    static_cast<Index>(num_inductors_++);
            }
        }
        external_device_branches_.push_back(p.branches[0]);
    }
    [[nodiscard]] const std::vector<Index>&
    external_device_branches() const noexcept {
        return external_device_branches_;
    }
    [[nodiscard]] const ExternalDeviceParams& external_device_params(Index b) const {
        return require_params_<ExternalDeviceParams>(
            b, "external_device_params", "an external device branch");
    }

    void add_saturable_inductor(
        Index branch_id,
        models::SaturableInductor::Params p) {
        entries_[branch_id] = Entry{p};
        // Piggy-back on the inductor numbering — saturable
        // and linear inductors share the same state-vector
        // segment.
        inductor_branch_var_id_[branch_id] =
            static_cast<Index>(num_inductors_++);
        saturable_inductor_branches_.push_back(branch_id);
    }

    [[nodiscard]] const std::vector<Index>&
    saturable_inductor_branches() const noexcept {
        return saturable_inductor_branches_;
    }

    /// Register a 3-terminal IGBT Level 1 (Layer 2 V14).
    /// `branch_id` is the collector→emitter Nonlinear branch;
    /// `gate_node_id` is the gate's node index. Layer 4 V14's
    /// `refresh_igbts_level1` stamps the 6 Jacobian entries
    /// per device per Newton iteration.
    void add_igbt_level1(
        Index branch_id, Index gate_node_id,
        models::IgbtLevel1::Params p) {
        entries_[branch_id] = Entry{p};
        igbt_level1_gate_node_id_[branch_id] = gate_node_id;
        igbt_level1_branches_.push_back(branch_id);
    }

    /// True when this branch is an IGBT carrying a turn-off
    /// tail. The Python engine router reads this to decide
    /// whether TR-BDF2 must refuse the circuit, so it is a
    /// predicate rather than an exposed params struct.
    [[nodiscard]] bool igbt_has_tail(Index branch_id) const {
        const auto it = entries_.find(branch_id);
        if (it == entries_.end()) {
            return false;
        }
        const auto* p = std::get_if<models::IgbtLevel1::Params>(
            &it->second);
        return p != nullptr && models::IgbtLevel1::has_tail(*p);
    }

    /// IGBT branch ids in insertion order. `IgbtTailHistory`
    /// walks this and keeps only the ones with a tail.
    [[nodiscard]] const std::vector<Index>&
    igbt_level1_branches() const noexcept {
        return igbt_level1_branches_;
    }

    [[nodiscard]] Index
    igbt_level1_gate_node(Index branch_id) const {
        const auto it =
            igbt_level1_gate_node_id_.find(branch_id);
        if (it == igbt_level1_gate_node_id_.end()) {
            throw std::out_of_range(std::format(
                "DevicePool::igbt_level1_gate_node: "
                "branch {} is not an IgbtLevel1",
                branch_id));
        }
        return it->second;
    }

    // -------- Layer 2 V2: transformer (coupled inductors) ------------------
    //
    // Couplings are PAIRS of already-added inductor branches.
    // The cross-term stamping happens in `assemble.hpp` AFTER
    // the per-branch loop completes (so the self-inductance
    // diagonals are already in place); same for the history
    // contribution in `HistoryState::compute_b_extra`.

    struct TransformerCoupling {
        Index primary_branch_id;
        Index secondary_branch_id;
        models::TwoWindingTransformer::Params params;
    };

    void add_transformer_coupling(
        Index primary_branch_id,
        Index secondary_branch_id,
        const models::TwoWindingTransformer::Params& p) {
        transformer_couplings_.push_back(
            TransformerCoupling{primary_branch_id,
                                  secondary_branch_id, p});
    }

    [[nodiscard]] const std::vector<TransformerCoupling>&
    transformer_couplings() const noexcept {
        return transformer_couplings_;
    }

    // -------- Controlled sources + waveform current sources ----------------
    //
    // `add-controlled-source-set`. Linear and mask-independent; stamped by
    // `stamping/stamp_controlled.hpp`. Every output branch is
    // `BranchKind::Source` (as for the DC current source and the VCVS);
    // only the CCVS adds a branch-current unknown. Current outputs follow
    // `add_current_source`: a positive value leaves at the branch `from`.

    /// VCCS: `branch_id` is the output (from → to); `cp`, `cn` sense.
    void add_vccs(Index branch_id, Index cp, Index cn,
                  models::VCCS::Params p) {
        entries_[branch_id] = Entry{p};
        control_nodes_[branch_id] = std::pair<Index, Index>{cp, cn};
    }

    /// CCCS: `control_branch_id` carries a current unknown (a source with
    /// a branch row or an inductor); the builder checks that.
    void add_cccs(Index branch_id, Index control_branch_id,
                  models::CCCS::Params p) {
        entries_[branch_id] = Entry{p};
        control_branch_[branch_id] = control_branch_id;
    }

    /// CCVS: a voltage source (own unknown) set by a sensed current.
    void add_ccvs(Index branch_id, Index control_branch_id,
                  models::CCVS::Params p) {
        entries_[branch_id] = Entry{p};
        source_branch_var_id_[branch_id] =
            static_cast<Index>(num_sources_++);
        control_branch_[branch_id] = control_branch_id;
    }

    /// Gyrator: `branch_id` is port 2 (p2_pos → p2_neg); port 1 is a node
    /// pair, as the ideal transformer's primary.
    void add_gyrator(Index branch_id, Index p1_pos, Index p1_neg,
                     models::Gyrator::Params p) {
        entries_[branch_id] = Entry{p};
        control_nodes_[branch_id] = std::pair<Index, Index>{p1_pos, p1_neg};
    }

    void add_sine_current_source(Index branch_id,
                                 models::SineCurrentSource::Params p) {
        entries_[branch_id] = Entry{std::move(p)};
    }
    void add_pulse_current_source(Index branch_id,
                                  models::PulseCurrentSource::Params p) {
        entries_[branch_id] = Entry{std::move(p)};
    }
    void add_pwl_current_source(Index branch_id,
                                models::PwlCurrentSource::Params p) {
        entries_[branch_id] = Entry{std::move(p)};
    }

    /// VCCS sense nodes, or gyrator port-1 nodes.
    [[nodiscard]] std::pair<Index, Index> control_nodes(Index branch_id) const {
        const auto it = control_nodes_.find(branch_id);
        if (it == control_nodes_.end()) {
            throw std::out_of_range(std::format(
                "DevicePool::control_nodes: branch {} is not a VCCS or "
                "a Gyrator", branch_id));
        }
        return it->second;
    }

    /// Branch whose current a CCCS / CCVS senses.
    [[nodiscard]] Index control_branch(Index branch_id) const {
        const auto it = control_branch_.find(branch_id);
        if (it == control_branch_.end()) {
            throw std::out_of_range(std::format(
                "DevicePool::control_branch: branch {} is not a CCCS or "
                "a CCVS", branch_id));
        }
        return it->second;
    }

    /// Absolute state-vector column of the sensed current.
    [[nodiscard]] Index control_column(Index branch_id,
                                       const topology::Graph& graph) const {
        const Index c = control_branch(branch_id);
        return is_voltage_source(c) ? branch_var_id_for_source(c, graph)
                                    : branch_var_id_for_inductor(c, graph);
    }

    [[nodiscard]] const models::VCCS::Params& vccs_params(Index b) const {
        return require_params_<models::VCCS::Params>(b, "vccs_params", "a VCCS");
    }
    [[nodiscard]] const models::CCCS::Params& cccs_params(Index b) const {
        return require_params_<models::CCCS::Params>(b, "cccs_params", "a CCCS");
    }
    [[nodiscard]] const models::CCVS::Params& ccvs_params(Index b) const {
        return require_params_<models::CCVS::Params>(b, "ccvs_params", "a CCVS");
    }
    [[nodiscard]] const models::Gyrator::Params& gyrator_params(Index b) const {
        return require_params_<models::Gyrator::Params>(
            b, "gyrator_params", "a Gyrator");
    }
    [[nodiscard]] const models::SineCurrentSource::Params&
    sine_current_source_params(Index b) const {
        return require_params_<models::SineCurrentSource::Params>(
            b, "sine_current_source_params", "a SineCurrentSource");
    }
    [[nodiscard]] const models::PulseCurrentSource::Params&
    pulse_current_source_params(Index b) const {
        return require_params_<models::PulseCurrentSource::Params>(
            b, "pulse_current_source_params", "a PulseCurrentSource");
    }
    [[nodiscard]] const models::PwlCurrentSource::Params&
    pwl_current_source_params(Index b) const {
        return require_params_<models::PwlCurrentSource::Params>(
            b, "pwl_current_source_params", "a PwlCurrentSource");
    }

    /// Value of a sine / pulse / table current source at `t` [A],
    /// leaving at the branch `from`.
    [[nodiscard]] Real current_waveform_value(Index b, Real t) const {
        const auto& e = entry_at(b);
        if (const auto* s = std::get_if<models::SineCurrentSource::Params>(&e)) {
            return models::SineCurrentSource::value_at(*s, t);
        }
        if (const auto* u = std::get_if<models::PulseCurrentSource::Params>(&e)) {
            return models::PulseCurrentSource::value_at(*u, t);
        }
        if (const auto* w = std::get_if<models::PwlCurrentSource::Params>(&e)) {
            return models::PwlCurrentSource::value_at(*w, t);
        }
        throw std::out_of_range(std::format(
            "DevicePool::current_waveform_value: branch {} is not a "
            "sine, pulse or table current source", b));
    }

    /// First declared corner strictly after `t` (pulse edges, table
    /// knots); +inf for a sine or when none is left.
    [[nodiscard]] Real current_waveform_next_breakpoint(Index b, Real t) const {
        const auto& e = entry_at(b);
        if (const auto* u = std::get_if<models::PulseCurrentSource::Params>(&e)) {
            return models::PulseCurrentSource::next_breakpoint_after(*u, t);
        }
        if (const auto* w = std::get_if<models::PwlCurrentSource::Params>(&e)) {
            return w->w.next_breakpoint_after(t);
        }
        return std::numeric_limits<Real>::infinity();
    }

    // -------- Lookups -------------------------------------------------------

    /// Does any device need a Newton solve? Read from `kKindCaps`
    /// (classes NewtonStatic / NewtonStateful), never from a hand list:
    /// the list this replaced omitted NonlinearCapacitor, and two
    /// engines then ran a junction capacitor as if it were absent.
    [[nodiscard]] bool requires_newton() const noexcept;
    /// Does any device need the static Newton chain
    /// (`make_combined_diode_mosfet_refresh`)? The stateful kinds bring
    /// their own wrappers inside the transient kernels.
    [[nodiscard]] bool requires_static_refresh() const noexcept;
    /// Alias of `requires_newton()`, kept for the bound Python API.
    [[nodiscard]] bool has_nonlinear_devices() const noexcept {
        return requires_newton();
    }

    // ---- add-permeance-magnetic-domain ------------------------------
    /// Mark `node` as a magnetic node (potential = MMF [A]). Ground is
    /// the shared reference and is never marked. Preflight refuses a
    /// magnetic island without a reference instead of tying it, counts a
    /// permeance on a magnetic node as a DC path, and the DC assembly
    /// writes flux conservation on a magnetic node that touches only
    /// permeances.
    void mark_flux_node(Index node) {
        if (node < 0) return;
        const auto it = std::ranges::lower_bound(flux_nodes_, node);
        if (it == flux_nodes_.end() || *it != node) flux_nodes_.insert(it, node);
    }
    [[nodiscard]] bool is_flux_node(Index node) const noexcept {
        return node >= 0 && std::ranges::binary_search(flux_nodes_, node);
    }
    /// Magnetic nodes, ascending.
    [[nodiscard]] const std::vector<Index>& flux_nodes() const noexcept {
        return flux_nodes_;
    }
    /// Geometry of a magnetic segment (area [m²], length [m]) for the
    /// B = Φ/A and H = F/l outputs; branches without geometry have none.
    struct MagneticGeometry {
        Index branch;
        Real area;
        Real length;
    };
    void set_magnetic_geometry(Index branch, Real area, Real length) {
        magnetic_geometry_.push_back(MagneticGeometry{branch, area, length});
    }
    [[nodiscard]] const std::vector<MagneticGeometry>& magnetic_geometry() const noexcept {
        return magnetic_geometry_;
    }

    /// Non-throwing companion to `kind_of`: is there a device
    /// registered on this branch at all? Diagnostic passes (the
    /// preflight sweep, error paths) need to ask without risking a
    /// second exception on top of the one they are explaining.
    [[nodiscard]] bool is_registered(Index branch_id) const noexcept {
        return entries_.find(branch_id) != entries_.end();
    }

    [[nodiscard]] StoredKind kind_of(Index branch_id) const {
        const auto it = entries_.find(branch_id);
        if (it == entries_.end()) {
            throw std::out_of_range(std::format(
                "DevicePool::kind_of: branch_id {} not registered",
                branch_id));
        }
        return static_cast<StoredKind>(it->second.index());
    }

    [[nodiscard]] const models::Resistor::Params&
    resistor_params(Index branch_id) const {
        return require_params_<models::Resistor::Params>(
            branch_id, "resistor_params", "a Resistor");
    }

    [[nodiscard]] const models::VoltageSource::Params&
    voltage_source_params(Index branch_id) const {
        return require_params_<models::VoltageSource::Params>(
            branch_id, "voltage_source_params", "a VoltageSource");
    }

    [[nodiscard]] const models::CurrentSource::Params&
    current_source_params(Index branch_id) const {
        return require_params_<models::CurrentSource::Params>(
            branch_id, "current_source_params", "a CurrentSource");
    }

    [[nodiscard]] const models::PWMVoltageSource::Params&
    pwm_voltage_source_params(Index branch_id) const {
        return require_params_<models::PWMVoltageSource::Params>(
            branch_id, "pwm_voltage_source_params",
            "a PWMVoltageSource");
    }

    [[nodiscard]] const models::SineVoltageSource::Params&
    sine_voltage_source_params(Index branch_id) const {
        return require_params_<models::SineVoltageSource::Params>(
            branch_id, "sine_voltage_source_params",
            "a SineVoltageSource");
    }

    [[nodiscard]] const models::PulseVoltageSource::Params&
    pulse_voltage_source_params(Index branch_id) const {
        return require_params_<models::PulseVoltageSource::Params>(
            branch_id, "pulse_voltage_source_params",
            "a PulseVoltageSource");
    }

    [[nodiscard]] const models::MosfetLevel1::Params&
    mosfet_level1_params(Index branch_id) const {
        return require_params_<models::MosfetLevel1::Params>(
            branch_id, "mosfet_level1_params", "a MosfetLevel1");
    }

    [[nodiscard]] const models::SaturableInductor::Params&
    saturable_inductor_params(Index branch_id) const {
        return require_params_<models::SaturableInductor::Params>(
            branch_id, "saturable_inductor_params",
            "a SaturableInductor");
    }

    /// Phase 4 C.1 — a charge-based Coss. Unlike an ordinary
    /// capacitor it has NO branch-current unknown and no linear
    /// companion: everything is stamped per Newton iteration by
    /// `refresh_nonlinear_capacitors`, which needs the step size
    /// and the previous (v, Q, i) — see
    /// `NonlinearCapacitorHistory`.
    void add_nonlinear_capacitor(
        Index branch_id,
        models::NonlinearCapacitor::Params p) {
        models::NonlinearCapacitor::validate(p);
        entries_[branch_id] = Entry{p};
        nonlinear_capacitor_branches_.push_back(branch_id);
    }

    [[nodiscard]] const models::NonlinearCapacitor::Params&
    nonlinear_capacitor_params(Index branch_id) const {
        return require_params_<models::NonlinearCapacitor::Params>(
            branch_id, "nonlinear_capacitor_params",
            "a NonlinearCapacitor");
    }

    [[nodiscard]] const std::vector<Index>&
    nonlinear_capacitor_branches() const noexcept {
        return nonlinear_capacitor_branches_;
    }

    [[nodiscard]] const models::VCVS::Params&
    vcvs_params(Index branch_id) const {
        return require_params_<models::VCVS::Params>(
            branch_id, "vcvs_params", "a VCVS");
    }

    [[nodiscard]] const models::IdealTransformer::Params&
    ideal_transformer_params(Index branch_id) const {
        return require_params_<models::IdealTransformer::Params>(
            branch_id, "ideal_transformer_params", "an IdealTransformer");
    }

    [[nodiscard]] const models::IgbtLevel1::Params&
    igbt_level1_params(Index branch_id) const {
        return require_params_<models::IgbtLevel1::Params>(
            branch_id, "igbt_level1_params", "an IgbtLevel1");
    }

    [[nodiscard]] Real switch_g_on(Index branch_id) const {
        return switch_params_at(branch_id).g_on;
    }
    [[nodiscard]] Real switch_g_off(Index branch_id) const {
        return switch_params_at(branch_id).g_off;
    }

    [[nodiscard]] const models::Capacitor::Params&
    capacitor_params(Index branch_id) const {
        return require_params_<models::Capacitor::Params>(
            branch_id, "capacitor_params", "a Capacitor");
    }

    [[nodiscard]] const models::Inductor::Params&
    inductor_params(Index branch_id) const {
        return require_params_<models::Inductor::Params>(
            branch_id, "inductor_params", "an Inductor");
    }

    [[nodiscard]] const models::SwitchedDiode::Params&
    diode_params(Index branch_id) const {
        return require_params_<models::SwitchedDiode::Params>(
            branch_id, "diode_params", "a Diode");
    }

    [[nodiscard]] const models::IdealDiode::Params&
    nonlinear_diode_params(Index branch_id) const {
        return require_params_<models::IdealDiode::Params>(
            branch_id, "nonlinear_diode_params", "a NonlinearDiode");
    }

    [[nodiscard]] const models::ShockleyDiode::Params&
    shockley_diode_params(Index branch_id) const {
        return require_params_<models::ShockleyDiode::Params>(
            branch_id, "shockley_diode_params", "a ShockleyDiode");
    }

    [[nodiscard]] const models::ExcessLoss::Params&
    excess_loss_params(Index branch_id) const {
        return require_params_<models::ExcessLoss::Params>(
            branch_id, "excess_loss_params", "an ExcessLoss");
    }

    [[nodiscard]] const models::TransmissionLine::Params&
    transmission_line_params(Index branch_id) const {
        return require_params_<models::TransmissionLine::Params>(
            branch_id, "transmission_line_params", "a TransmissionLine");
    }

    /// Iterate diode branch ids in insertion (= branch) order.
    [[nodiscard]] std::span<const Index> diode_branches() const noexcept {
        return std::span<const Index>{diode_branches_.data(),
                                       diode_branches_.size()};
    }

    [[nodiscard]] Size num_diodes() const noexcept {
        return diode_branches_.size();
    }

    // -------- State-vector layout helpers -----------------------------------

    /// Returns the absolute state-vector index of the branch-current
    /// unknown for a Source-kind branch. Throws if the branch_id is
    /// not registered as a voltage source.
    ///
    /// The "absolute" index requires knowing the graph's node count
    /// (sources sit at [N, N+M)). The pool stores only the relative
    /// offset; callers add `graph.num_nodes()` to translate.
    [[nodiscard]] Index branch_var_id_for_source(
        Index branch_id, const topology::Graph& graph) const {
        const auto it = source_branch_var_id_.find(branch_id);
        if (it == source_branch_var_id_.end()) {
            throw std::out_of_range(std::format(
                "DevicePool::branch_var_id_for_source: "
                "branch {} is not a VoltageSource",
                branch_id));
        }
        return static_cast<Index>(graph.num_nodes()) + it->second;
    }

    [[nodiscard]] Size num_voltage_sources() const noexcept {
        return num_sources_;
    }

    /// Absolute state-vector index for an inductor's branch-current
    /// unknown. Throws if the branch is not registered as an
    /// Inductor.
    ///
    /// Layout (left to right):
    ///   [v_0 .. v_{N-1}]  [i_src_0 .. i_src_{M-1}]  [i_L_0 .. i_L_{K-1}]
    ///                                                ^
    ///                                                this region
    ///
    /// Absolute index = num_nodes + num_voltage_sources + relative_offset.
    [[nodiscard]] Index branch_var_id_for_inductor(
        Index branch_id, const topology::Graph& graph) const {
        const auto it = inductor_branch_var_id_.find(branch_id);
        if (it == inductor_branch_var_id_.end()) {
            throw std::out_of_range(std::format(
                "DevicePool::branch_var_id_for_inductor: "
                "branch {} is not an Inductor",
                branch_id));
        }
        return static_cast<Index>(graph.num_nodes()) +
               static_cast<Index>(num_sources_) + it->second;
    }

    [[nodiscard]] Size num_inductors() const noexcept {
        return num_inductors_;
    }

    /// Cheap predicate set used by builder-level helpers
    /// (`CircuitBuilder::initial_state`) to dispatch IC placement
    /// without throwing. Each is O(1) hash lookup.
    [[nodiscard]] bool is_inductor(Index branch_id) const noexcept {
        return inductor_branch_var_id_.contains(branch_id);
    }
    [[nodiscard]] bool is_voltage_source(Index branch_id) const noexcept {
        return source_branch_var_id_.contains(branch_id);
    }
    [[nodiscard]] bool is_capacitor(Index branch_id) const noexcept {
        const auto it = entries_.find(branch_id);
        if (it == entries_.end()) return false;
        return std::visit(
            []<typename T>(const T&) noexcept -> bool {
                return std::is_same_v<std::decay_t<T>,
                                       models::Capacitor::Params>;
            },
            it->second);
    }

    /// Total count of dynamic devices (Capacitor + Inductor). Used
    /// by Layer 5's HistoryState to size itself.
    ///
    /// Implemented via `std::visit` so adding a new dynamic-device
    /// alternative to `Entry` causes a compile error here unless
    /// it's explicitly classified (compiler reminds you to update
    /// the visitor — exhaustiveness check on a closed variant).
    /// Registered devices; an insert moves the stored parameters.
    [[nodiscard]] Size num_entries() const noexcept { return entries_.size(); }

    [[nodiscard]] Size num_dynamic_branches() const noexcept {
        Size n = 0;
        for (const auto& [_, entry] : entries_) {
            n += std::visit(
                []<typename T>(const T&) noexcept -> Size {
                    using Pure = std::decay_t<T>;
                    return std::is_same_v<Pure,
                               models::Capacitor::Params> ||
                           std::is_same_v<Pure,
                               models::Inductor::Params>
                        ? Size{1} : Size{0};
                },
                entry);
        }
        return n;
    }

    [[nodiscard]] Size state_size(const topology::Graph& graph) const noexcept {
        return static_cast<Size>(graph.num_nodes()) + num_sources_ +
               num_inductors_ + num_branch_switches_;
    }

    // -------- add-branch-form-ideal-switch: branch-form switches ------------
    //
    // Layout: [nodes][V-source currents][inductor currents][branch-form
    // switch currents]. A switch or diode registered here is stamped by
    // `stamping::stamp_switch_branch_form` (design D1) instead of the
    // conductance pair.

    /// Mark an already-registered switch or diode as branch form.
    void set_branch_form(Index branch_id, Real R_on) {
        if (!branch_form_.contains(branch_id)) {
            branch_form_[branch_id] = BranchForm{
                R_on, static_cast<Index>(num_branch_switches_++)};
        } else {
            branch_form_[branch_id].R_on = R_on;
        }
    }

    // add-in-kernel-event-losses: loss ports (CircuitBuilder::
    // set_device_losses validates them; a run resolves the names).
    /// Add or replace the loss port of `spec.device`.
    void set_device_losses(thermal::DeviceLossSpec spec) {
        for (auto& s : device_losses_) {
            if (s.device == spec.device) {
                s = std::move(spec);
                return;
            }
        }
        device_losses_.push_back(std::move(spec));
    }
    [[nodiscard]] const std::vector<thermal::DeviceLossSpec>&
    device_losses() const noexcept {
        return device_losses_;
    }

    [[nodiscard]] bool is_branch_form(Index branch_id) const noexcept {
        return branch_form_.contains(branch_id);
    }

    [[nodiscard]] Size num_branch_switches() const noexcept {
        return num_branch_switches_;
    }

    [[nodiscard]] Real branch_R_on(Index branch_id) const {
        const auto it = branch_form_.find(branch_id);
        if (it == branch_form_.end()) {
            throw std::out_of_range(std::format(
                "DevicePool::branch_R_on: branch {} is not in branch form",
                branch_id));
        }
        return it->second.R_on;
    }

    /// Absolute state index of a branch-form switch's current, or -1.
    [[nodiscard]] Index branch_var_id_for_switch(
        Index branch_id, const topology::Graph& graph) const noexcept {
        const auto it = branch_form_.find(branch_id);
        if (it == branch_form_.end()) return -1;
        return static_cast<Index>(graph.num_nodes()) +
               static_cast<Index>(num_sources_ + num_inductors_) +
               it->second.rel;
    }

    // -------- Switch / parameter affected-column helpers (v1.4.0) -----------
    //
    // `openspec/changes/add-generalised-path-refactor` Part A — the
    // multi-bit path-union routing in `PwlStateSpaceCache::solve_rank1`
    // queries these helpers to assemble the union of MNA columns
    // affected by a set of toggled switches.
    //
    // A switch between nodes (from, to) stamps its conductance at the
    // diagonal entries (from, from) + (to, to) and the off-diagonal
    // entries (from, to) + (to, from). In MNA column space, this means
    // toggling that switch changes the values of columns `from` AND `to`
    // (the off-diagonal entries live IN those columns). Ground-anchored
    // endpoints (node < 0) are skipped.

    /// Columns in J that change when the `sw_idx`-th switch toggles.
    /// `sw_idx` is the switch's index (0..num_switches-1), not its
    /// branch_id; this matches the bit ordering of `SwitchStateMask`.
    /// Throws `std::out_of_range` if `sw_idx >= graph.num_switches()`.
    [[nodiscard]] std::vector<Index> columns_affected_by_switch(
        Size sw_idx, const topology::Graph& graph) const {
        Size cur = 0;
        for (Index b_id = 0; b_id < graph.num_branches(); ++b_id) {
            const auto& branch = graph.branch(b_id);
            if (branch.kind != topology::BranchKind::Switch) continue;
            if (cur == sw_idx) {
                std::vector<Index> cols;
                cols.reserve(3);
                if (branch.from >= 0) cols.push_back(branch.from);
                if (branch.to   >= 0) cols.push_back(branch.to);
                // Branch form: the flip rewrites row `var` (columns from,
                // to and var).
                if (const Index v = branch_var_id_for_switch(branch.id, graph);
                    v >= 0) {
                    cols.push_back(v);
                }
                return cols;
            }
            ++cur;
        }
        throw std::out_of_range(std::format(
            "DevicePool::columns_affected_by_switch: sw_idx {} "
            ">= num_switches ({})",
            sw_idx, graph.num_switches()));
    }

    /// Columns in J that change when `branch_id`'s parameter values
    /// change (with topology fixed). Used by
    /// `PwlStateSpaceCache::refactor_parametric` to identify the
    /// minimum set of columns to re-stamp + path-refactor after a
    /// user-driven parameter sweep / Monte Carlo update.
    ///
    /// The mapping follows the MNA stamping rules:
    ///   * Resistor/Switch/Capacitor (admittance-stamped between two
    ///     nodes): both endpoint columns (skipping ground).
    ///   * Inductor (companion-stamped with branch-current row): the
    ///     branch-current column only — the inductor's L value enters
    ///     the constraint row as `-L·(2/dt)·i_L` at the inductor's
    ///     own branch-current column. The endpoint v rows are
    ///     unaffected when L changes (only the branch-current column
    ///     entry shifts).
    ///   * VoltageSource: the source-current column (one column). The
    ///     value V affects ONLY the RHS `b_constant`, not J — so the
    ///     returned column set is empty for sources. Callers updating
    ///     a source value should re-stamp `b_constant` separately.
    ///   * Other (CurrentSource, Diode, MOSFET, etc.): currently not
    ///     supported in the parametric-refactor pipeline → empty set
    ///     (caller falls back to full re-build of the cache).
    ///
    /// Returns an empty vector for any branch whose parameter change
    /// is NOT expressible as a path-based update over the existing
    /// sparsity pattern. The caller (refactor_parametric) treats an
    /// empty return as "force fallback to full re-build".
    [[nodiscard]] std::vector<Index> columns_affected_by_branch(
        Index branch_id, const topology::Graph& graph) const {
        const auto it = entries_.find(branch_id);
        if (it == entries_.end()) {
            return {};
        }
        const auto& branch = graph.branch(branch_id);
        const StoredKind sk = static_cast<StoredKind>(it->second.index());
        std::vector<Index> cols;
        switch (sk) {
            case StoredKind::Resistor:
            case StoredKind::Capacitor:
                if (branch.from >= 0) cols.push_back(branch.from);
                if (branch.to   >= 0) cols.push_back(branch.to);
                break;
            case StoredKind::Switch:
            case StoredKind::Diode:
                if (branch.from >= 0) cols.push_back(branch.from);
                if (branch.to   >= 0) cols.push_back(branch.to);
                if (const Index v = branch_var_id_for_switch(branch_id, graph);
                    v >= 0) {
                    cols.push_back(v);
                }
                break;
            case StoredKind::Inductor: {
                // Inductor's L value enters the branch-current
                // constraint row only. The col we touch is the
                // inductor's branch-current state slot.
                cols.push_back(branch_var_id_for_inductor(branch_id,
                                                            graph));
                break;
            }
            case StoredKind::VoltageSource:
                // Pure-RHS update — no J entries depend on V. Caller
                // gets an empty set, signalling "stamp b_constant
                // only, no refactor needed". A future revision may
                // expose this distinction via a separate method; for
                // now `empty cols ⇒ no path-refactor work to do on J`.
                break;
            default:
                // Other devices (CurrentSource, Diode, MOSFET, etc.)
                // are out of scope for the v1.4.0 parametric pipeline.
                // Returning empty triggers full-rebuild fallback.
                break;
        }
        return cols;
    }

    // -------- Parameter mutators (v1.4.0 — parametric refactor) -------------
    //
    // Modify a stored parameter in place. Pre-conditions:
    //   * `branch_id` is registered with the expected device kind
    //     (throws std::out_of_range otherwise).
    //   * The topology is unchanged (these mutators do NOT add or
    //     remove devices). Use with `PwlStateSpaceCache::refactor_parametric`.
    //
    // Storage is std::variant inside Entry; we write the new value
    // back via std::get_if + reassignment.

    /// Update a resistor's resistance value (ohms). Matches the
    /// builder convention `add_resistor(name, from, to, R_ohms)` —
    /// the pool stores conductance G = 1/R, so we convert here.
    void update_resistor_R(Index branch_id, Real new_R_ohms) {
        auto& entry = require_entry_(branch_id, "update_resistor_R");
        if (auto* p = std::get_if<models::Resistor::Params>(&entry)) {
            p->G = Real{1} / new_R_ohms;
        } else {
            throw std::out_of_range(std::format(
                "DevicePool::update_resistor_R: branch {} "
                "is not a Resistor", branch_id));
        }
    }

    void update_inductor_L(Index branch_id, Real new_L) {
        auto& entry = require_entry_(branch_id, "update_inductor_L");
        if (auto* p = std::get_if<models::Inductor::Params>(&entry)) {
            p->L = new_L;
        } else {
            throw std::out_of_range(std::format(
                "DevicePool::update_inductor_L: branch {} "
                "is not an Inductor", branch_id));
        }
    }

    void update_capacitor_C(Index branch_id, Real new_C) {
        auto& entry = require_entry_(branch_id, "update_capacitor_C");
        if (auto* p = std::get_if<models::Capacitor::Params>(&entry)) {
            p->C = new_C;
        } else {
            throw std::out_of_range(std::format(
                "DevicePool::update_capacitor_C: branch {} "
                "is not a Capacitor", branch_id));
        }
    }

    void update_voltage_source_V(Index branch_id, Real new_V) {
        auto& entry = require_entry_(branch_id, "update_voltage_source_V");
        if (auto* p = std::get_if<models::VoltageSource::Params>(&entry)) {
            p->V = new_V;
        } else {
            throw std::out_of_range(std::format(
                "DevicePool::update_voltage_source_V: branch {} "
                "is not a VoltageSource", branch_id));
        }
    }

    /// Update a PWL switch's on-state conductance (and branch-form R_on if
    /// registered in branch form). Used by online electrothermal feedback.
    void update_switch_g_on(Index branch_id, Real new_g_on) {
        auto& entry = require_entry_(branch_id, "update_switch_g_on");
        if (auto* p = std::get_if<SwitchParams>(&entry)) {
            p->g_on = new_g_on;
            if (auto it = branch_form_.find(branch_id);
                it != branch_form_.end()) {
                it->second.R_on = Real{1} / new_g_on;
            }
        } else {
            throw std::out_of_range(std::format(
                "DevicePool::update_switch_g_on: branch {} "
                "is not a Switch", branch_id));
        }
    }

    /// Update a PWL diode's on-state parameters (g_on, V_f, V_th) and
    /// branch-form R_on if registered in branch form.
    void update_diode_on_state(Index branch_id, Real new_g_on, Real new_v_f,
                               Real new_v_th) {
        auto& entry = require_entry_(branch_id, "update_diode_on_state");
        if (auto* p = std::get_if<models::SwitchedDiode::Params>(&entry)) {
            p->g_on = new_g_on;
            p->V_f = new_v_f;
            p->V_th = new_v_th;
            if (auto it = branch_form_.find(branch_id);
                it != branch_form_.end()) {
                it->second.R_on = Real{1} / new_g_on;
            }
        } else {
            throw std::out_of_range(std::format(
                "DevicePool::update_diode_on_state: branch {} "
                "is not a Diode", branch_id));
        }
    }

private:
    // The alternative order is locked to `StoredKind`: index 0 is
    // Resistor, 1 is VoltageSource, … — `kind_of` casts the variant
    // index directly to StoredKind, so DO NOT reorder.
    using Entry = std::variant<models::Resistor::Params,
                                models::VoltageSource::Params,
                                SwitchParams,
                                models::Capacitor::Params,
                                models::Inductor::Params,
                                models::SwitchedDiode::Params,
                                models::IdealDiode::Params,
                                models::CurrentSource::Params,
                                models::PWMVoltageSource::Params,
                                models::SineVoltageSource::Params,
                                models::PulseVoltageSource::Params,
                                models::MosfetLevel1::Params,
                                models::IgbtLevel1::Params,
                                models::VCVS::Params,
                                models::SaturableInductor::Params,
                                models::NonlinearCapacitor::Params,
                                models::ShockleyDiode::Params,
                                models::LauritzenDiode::Params,
                                models::PmsmMna::Params,
                                models::IdealTransformer::Params,
                                models::VCCS::Params,
                                models::CCCS::Params,
                                models::CCVS::Params,
                                models::Gyrator::Params,
                                models::SineCurrentSource::Params,
                                models::PulseCurrentSource::Params,
                                models::PwlCurrentSource::Params,
                                models::InductionMachineMna::Params,
                                ExternalDeviceParams,
                                models::ExcessLoss::Params,
                                models::TransmissionLine::Params>;

public:
    /// Number of device kinds; `kKindCaps` must have this many rows.
    static constexpr std::size_t kNumKinds = std::variant_size_v<Entry>;

    // add-immutable-circuit-ir: the generic field table (ir/fields.hpp)
    // reads and writes a branch's parameters through these.
    using ParamsVariant = Entry;
    [[nodiscard]] const ParamsVariant& params_of(Index branch_id) const {
        return entry_at(branch_id);
    }
    /// Mutable access for `ir` value updates; the caller re-syncs the
    /// copies the pool keeps (`sync_derived_values`).
    [[nodiscard]] ParamsVariant& params_of_mut(Index branch_id) {
        return require_entry_(branch_id, "params_of_mut");
    }
    /// Re-derive the values the pool stores twice after branch
    /// `branch_id`'s parameters changed: a PMSM's per-machine record and
    /// its three phase entries; the self-inductances of every coupling
    /// that names an inductor. Each copy is what the add path writes.
    void sync_derived_values(Index branch_id) {
        const auto& e = entry_at(branch_id);
        if (const auto* pm = std::get_if<models::PmsmMna::Params>(&e)) {
            const auto p = *pm;
            for (auto& mach : pmsm_mna_machines_) {
                if (std::find(mach.branch_id.begin(), mach.branch_id.end(),
                              branch_id) == mach.branch_id.end()) continue;
                mach.params = p;
                for (const Index b : mach.branch_id) entries_[b] = Entry{p};
            }
        }
        if (const auto* im =
                std::get_if<models::InductionMachineMna::Params>(&e)) {
            const auto p = *im;
            for (auto& mach : induction_machines_) {
                if (std::find(mach.branch_id.begin(), mach.branch_id.end(),
                              branch_id) == mach.branch_id.end()) continue;
                mach.params = p;
                for (const Index b : mach.branch_id) entries_[b] = Entry{p};
            }
        }
        if (const auto* tl = std::get_if<models::TransmissionLine::Params>(&e)) {
            entries_[line_partner(branch_id)] = Entry{*tl};   // one line, two ports
        }
        if (const auto* ind = std::get_if<models::Inductor::Params>(&e)) {
            for (auto& c : transformer_couplings_) {
                if (c.primary_branch_id == branch_id) c.params.L_p = ind->L;
                if (c.secondary_branch_id == branch_id) c.params.L_s = ind->L;
            }
        }
    }

private:
    // ---- Compile-time source-of-truth guard (audit 2026-05, #17) ----------
    // `kind_of()` / `has_nonlinear_devices()` cast the variant index straight
    // to `StoredKind`, so the enum and the `Entry` alternative list MUST stay
    // in lock-step. These asserts turn a silent desync — which would mislabel
    // every device and corrupt dispatch — into a build error: adding or
    // reordering a device fails to compile until BOTH lists agree.
    template <StoredKind K, typename P>
    static constexpr bool kind_maps_to_ = std::is_same_v<
        std::variant_alternative_t<static_cast<std::size_t>(K), Entry>, P>;

    static_assert(std::variant_size_v<Entry> == 31,
        "StoredKind has 31 values; Entry must list 31 alternatives in the "
        "same order — update both together.");
    static_assert(kind_maps_to_<StoredKind::Resistor,           models::Resistor::Params>);
    static_assert(kind_maps_to_<StoredKind::VoltageSource,      models::VoltageSource::Params>);
    static_assert(kind_maps_to_<StoredKind::Switch,             SwitchParams>);
    static_assert(kind_maps_to_<StoredKind::Capacitor,          models::Capacitor::Params>);
    static_assert(kind_maps_to_<StoredKind::Inductor,           models::Inductor::Params>);
    static_assert(kind_maps_to_<StoredKind::Diode,              models::SwitchedDiode::Params>);
    static_assert(kind_maps_to_<StoredKind::NonlinearDiode,     models::IdealDiode::Params>);
    static_assert(kind_maps_to_<StoredKind::CurrentSource,      models::CurrentSource::Params>);
    static_assert(kind_maps_to_<StoredKind::PWMVoltageSource,   models::PWMVoltageSource::Params>);
    static_assert(kind_maps_to_<StoredKind::SineVoltageSource,  models::SineVoltageSource::Params>);
    static_assert(kind_maps_to_<StoredKind::PulseVoltageSource, models::PulseVoltageSource::Params>);
    static_assert(kind_maps_to_<StoredKind::MosfetLevel1,       models::MosfetLevel1::Params>);
    static_assert(kind_maps_to_<StoredKind::IgbtLevel1,         models::IgbtLevel1::Params>);
    static_assert(kind_maps_to_<StoredKind::VCVS,               models::VCVS::Params>);
    static_assert(kind_maps_to_<StoredKind::SaturableInductor,  models::SaturableInductor::Params>);
    static_assert(kind_maps_to_<StoredKind::NonlinearCapacitor, models::NonlinearCapacitor::Params>);
    static_assert(kind_maps_to_<StoredKind::ShockleyDiode,      models::ShockleyDiode::Params>);
    static_assert(kind_maps_to_<StoredKind::LauritzenDiode,     models::LauritzenDiode::Params>);
    static_assert(kind_maps_to_<StoredKind::PmsmMna,            models::PmsmMna::Params>);
    static_assert(kind_maps_to_<StoredKind::IdealTransformer,   models::IdealTransformer::Params>);
    static_assert(kind_maps_to_<StoredKind::VCCS,               models::VCCS::Params>);
    static_assert(kind_maps_to_<StoredKind::CCCS,               models::CCCS::Params>);
    static_assert(kind_maps_to_<StoredKind::CCVS,               models::CCVS::Params>);
    static_assert(kind_maps_to_<StoredKind::Gyrator,            models::Gyrator::Params>);
    static_assert(kind_maps_to_<StoredKind::SineCurrentSource,  models::SineCurrentSource::Params>);
    static_assert(kind_maps_to_<StoredKind::PulseCurrentSource, models::PulseCurrentSource::Params>);
    static_assert(kind_maps_to_<StoredKind::PwlCurrentSource,   models::PwlCurrentSource::Params>);
    static_assert(kind_maps_to_<StoredKind::InductionMachineMna, models::InductionMachineMna::Params>);
    static_assert(kind_maps_to_<StoredKind::ExternalDevice,     ExternalDeviceParams>);
    static_assert(kind_maps_to_<StoredKind::ExcessLoss,         models::ExcessLoss::Params>);
    static_assert(kind_maps_to_<StoredKind::TransmissionLine,   models::TransmissionLine::Params>);

    [[nodiscard]] const Entry& entry_at(Index branch_id) const {
        const auto it = entries_.find(branch_id);
        if (it == entries_.end()) {
            throw std::out_of_range(std::format(
                "DevicePool: branch_id {} not registered",
                branch_id));
        }
        return it->second;
    }

    /// Non-const counterpart used by the `update_*` mutators.
    /// `method_name` surfaces in the std::out_of_range message so
    /// debug output names the offending API path.
    [[nodiscard]] Entry& require_entry_(
        Index branch_id, std::string_view method_name) {
        auto it = entries_.find(branch_id);
        if (it == entries_.end()) {
            throw std::out_of_range(std::format(
                "DevicePool::{}: branch_id {} not registered",
                method_name, branch_id));
        }
        return it->second;
    }

    /// Single-shot `get_if`-based accessor. Avoids the double
    /// type-id dispatch of `holds_alternative + std::get` (which
    /// the compiler can usually fold but isn't required to), and
    /// collapses the per-device accessor body to a one-liner.
    /// `kind_label` is the human-readable device kind ("a Resistor",
    /// "an Inductor", …) — the leading article is part of the label
    /// so we get grammar right in error messages.
    template <typename T>
    [[nodiscard]] const T& require_params_(
        Index branch_id,
        std::string_view method_name,
        std::string_view kind_label) const {
        const auto& entry = entry_at(branch_id);
        if (const auto* p = std::get_if<T>(&entry)) {
            return *p;
        }
        throw std::out_of_range(std::format(
            "DevicePool::{}: branch {} is not {}",
            method_name, branch_id, kind_label));
    }

    [[nodiscard]] const SwitchParams& switch_params_at(
        Index branch_id) const {
        return require_params_<SwitchParams>(
            branch_id, "switch_params", "a Switch");
    }

    numeric::Dictionary<Index, Entry> entries_;
    // Sources also get a relative branch-current-row offset assigned
    // at insertion time. The absolute index is offset by
    // graph.num_nodes() at lookup time.
    numeric::Dictionary<Index, Index> source_branch_var_id_;
    Size num_sources_ = 0;

    // Inductors live AFTER sources in the state vector:
    //   [v_0 .. v_{N-1}]  [i_src_0 .. i_src_{M-1}]  [i_L_0 .. i_L_{K-1}]
    // The absolute index = num_nodes + num_sources + relative_offset.
    numeric::Dictionary<Index, Index> inductor_branch_var_id_;
    Size num_inductors_ = 0;

    // add-branch-form-ideal-switch: switches / diodes in branch form carry
    // a current unknown AFTER the inductors (relative offset `rel`) and a
    // series R_on (>= 0). Their g_off stays in the switch / diode params.
    struct BranchForm {
        Real R_on;
        Index rel;
    };
    numeric::Dictionary<Index, BranchForm> branch_form_;
    Size num_branch_switches_ = 0;
    std::vector<thermal::DeviceLossSpec> device_losses_;

    // Diode branches in insertion order. Layer 5 V2's
    // DiodeEventState iterates this list to build per-diode
    // tracking entries.
    std::vector<Index> diode_branches_;
    Size num_gated_ = 0;   // gated SwitchedDiodes among them

    // Layer 2 V13: MOSFET Level 1 — extra storage for the
    // gate node id per drain→source branch. The branch
    // itself lives in `entries_` as a `MosfetLevel1::Params`
    // entry; the gate node is a separate associative lookup.
    numeric::Dictionary<Index, Index> mosfet_level1_gate_node_id_;

    // Layer 2 V14: IGBT Level 1 — same gate-node lookup
    // pattern as MOSFET. The branch is collector→emitter.
    numeric::Dictionary<Index, Index> igbt_level1_gate_node_id_;

    // Layer 2 V15: VCVS — per-branch (in_pos, in_neg) node
    // references for the sense inputs.
    numeric::Dictionary<Index, std::pair<Index, Index>>
        vcvs_input_nodes_;
    std::unordered_map<Index, std::pair<Index, Index>>
        ideal_transformer_primary_nodes_;

    // Layer 2 V17: SaturableInductor branches, in insertion
    // order. Used by the Newton refresh + history tracker to
    // iterate just the saturable inductors without scanning
    // every Nonlinear branch.
    std::vector<Index> saturable_inductor_branches_;
    std::vector<Index> external_device_branches_;
    std::vector<Index> nonlinear_capacitor_branches_;
    std::vector<Index> lauritzen_diode_branches_;
    std::vector<PmsmMnaMachine> pmsm_mna_machines_;
    std::vector<InductionMachine> induction_machines_;
    std::vector<Index> igbt_level1_branches_;
    Size num_excess_loss_ = 0;
    std::vector<LinePair> line_pairs_;

    // Layer 2 V2: transformer coupling registry. Each entry
    // pairs two already-added inductor branches with the
    // coupling parameters (L_p, L_s, k → M).
    std::vector<TransformerCoupling> transformer_couplings_;

    // add-controlled-source-set: VCCS sense / gyrator port-1 nodes, and
    // the branch a CCCS / CCVS senses.
    numeric::Dictionary<Index, std::pair<Index, Index>> control_nodes_;
    numeric::Dictionary<Index, Index> control_branch_;

    // add-permeance-magnetic-domain: magnetic nodes (sorted) and segment
    // geometry, in insertion order.
    std::vector<Index> flux_nodes_;
    std::vector<MagneticGeometry> magnetic_geometry_;
};

/// One row per `StoredKind`, in enum order: the kind's name (spelled as
/// the Python `StoredKind` member), its solve class and the engines that
/// simulate it. Every "does this circuit need Newton" and "can engine E
/// run kind K" decision is derived from this table; a new kind is one
/// added row (the static_assert below fails the build until it exists).
// add-unified-device-interface 10.2: the Newton kinds the AC sweep
// linearises at the DC operating point from their Device law
// (analysis/linearize.hpp), each with its analytic small-signal test.
inline constexpr std::uint8_t kNewtonAc =
    static_cast<std::uint8_t>(kNewtonEngines | engine_bit(Engine::AcSweep));
inline constexpr auto kKindCaps = std::to_array<KindCaps>({
    {"Resistor",           SolveClass::Linear,         kAllEngines},
    {"VoltageSource",      SolveClass::Source,         kAllEngines},
    {"Switch",             SolveClass::Switch,         kAllEngines},
    {"Capacitor",          SolveClass::Linear,         kAllEngines},
    {"Inductor",           SolveClass::Linear,         kAllEngines},
    // BDF1 has no diode event iteration: the bit would stay frozen.
    {"Diode",              SolveClass::PwlDiode,       kAllEngines & ~engine_bit(Engine::Bdf1)},
    {"NonlinearDiode", SolveClass::NewtonStatic, kNewtonAc},
    {"CurrentSource",      SolveClass::Source,         kAllEngines},
    {"PWMVoltageSource",   SolveClass::Source,         kAllEngines},
    {"SineVoltageSource",  SolveClass::Source,         kAllEngines},
    {"PulseVoltageSource", SolveClass::Source,         kAllEngines},
    {"MosfetLevel1", SolveClass::NewtonStatic, kNewtonAc},
    {"IgbtLevel1", SolveClass::NewtonStatic, kNewtonAc},
    {"VCVS",               SolveClass::Linear,         kAllEngines},
    {"SaturableInductor", SolveClass::NewtonStateful, kNewtonAc},
    {"NonlinearCapacitor", SolveClass::NewtonStateful, kNewtonAc},
    {"ShockleyDiode", SolveClass::NewtonStatic, kNewtonAc},
    {"LauritzenDiode", SolveClass::NewtonStateful, kNewtonAc},
    {"PmsmMna", SolveClass::NewtonStateful, kNewtonAc},
    {"IdealTransformer",   SolveClass::Linear,         kAllEngines},
    // add-controlled-source-set: linear stamps in the cached matrix and
    // current waveforms overlaid on the node rows (no AC excitation).
    {"VCCS",               SolveClass::Linear,         kAllEngines},
    {"CCCS",               SolveClass::Linear,         kAllEngines},
    {"CCVS",               SolveClass::Linear,         kAllEngines},
    {"Gyrator",            SolveClass::Linear,         kAllEngines},
    {"SineCurrentSource",  SolveClass::Source,         kAllEngines},
    {"PulseCurrentSource", SolveClass::Source,         kAllEngines},
    {"PwlCurrentSource",   SolveClass::Source,         kAllEngines},
    // Speed-dependent (bilinear ω·λ_r): not LTI between events, so no
    // exact propagator; no small-signal stamp in the AC sweep yet.
    {"InductionMachineMna", SolveClass::NewtonStateful, kNewtonEngines},
    // add-external-device-abi: Newton through its own law on pwl / trbdf2;
    // the exact engine and the AC sweep refuse it by name (never linearised).
    // ac_sweep: linearised at the DC operating point (∂f/∂x, ∂q/∂x)
    {"ExternalDevice",     SolveClass::NewtonStateful,
     kNewtonEngines | engine_bit(Engine::AcSweep)},
    // add-permeance-magnetic-domain 4.2: a static law on pwl / trbdf2 (and
    // esdirk43's stage form); not LTI, so the exact engine refuses it; the
    // AC sweep linearises it at the DC point (at zero flux rate: the
    // regularised core, a magnetic resistance c/√ε).
    {"ExcessLoss",         SolveClass::NewtonStatic,   kNewtonAc},
    // add-realistic-passives D18: the Bergeron line. pwl / trbdf2 (h <= tau;
    // integrator='esdirk43' refuses it by name in slice 1); the exact
    // engine refuses it (a delay is not a finite LTI state); bdf1 refuses
    // it; the AC sweep stamps the exact two-port (cos / sin of omega*tau).
    {"TransmissionLine",   SolveClass::LinearDelay,
     static_cast<std::uint8_t>(engine_bit(Engine::FixedTrap) |
                               engine_bit(Engine::TrBdf2) |
                               engine_bit(Engine::AcSweep))},
});
/// add-branch-form-ideal-switch D7 / task 4.3: the BRANCH form of the
/// Switch and Diode kinds (a form, not a kind: one row each, by the
/// kind's name). The fixed trapezoid, TR-BDF2 and dsed run both; the AC
/// sweep stamps both at the caller's mask with the transient's assembler
/// (a linear constraint row per device); bdf1 (retired) refuses by name
/// (`feature='branch_form'`).
struct FormCaps {
    std::string_view name;      // "Switch" / "Diode"
    DevicePool::StoredKind kind;
    std::uint8_t engines;
    [[nodiscard]] constexpr bool supports(Engine e) const noexcept {
        return (engines & engine_bit(e)) != 0;
    }
};
inline constexpr auto kBranchFormCaps = std::to_array<FormCaps>({
    {"Switch", DevicePool::StoredKind::Switch,
     static_cast<std::uint8_t>(engine_bit(Engine::FixedTrap) |
                               engine_bit(Engine::TrBdf2) |
                               engine_bit(Engine::Dsed) |
                               engine_bit(Engine::AcSweep))},
    {"Diode", DevicePool::StoredKind::Diode,
     static_cast<std::uint8_t>(engine_bit(Engine::FixedTrap) |
                               engine_bit(Engine::TrBdf2) |
                               engine_bit(Engine::Dsed) |
                               engine_bit(Engine::AcSweep))},
});

/// add-pwl-igbt-and-thyristor: the GATED forms of the Diode kind (IGBT /
/// GTO hold the gate, thyristor / TRIAC latch). bdf1 has no diode
/// iteration; the AC sweep is linear at the supplied mask.
struct GatedCaps {
    std::string_view name;      // "GateHeld" / "Latching"
    models::SwitchedDiode::Gate gate;
    std::uint8_t engines;
    [[nodiscard]] constexpr bool supports(Engine e) const noexcept {
        return (engines & engine_bit(e)) != 0;
    }
};
inline constexpr std::uint8_t kGatedEngines = static_cast<std::uint8_t>(
    engine_bit(Engine::FixedTrap) | engine_bit(Engine::TrBdf2) |
    engine_bit(Engine::AcSweep));
inline constexpr auto kGatedCaps = std::to_array<GatedCaps>({
    {"GateHeld", models::SwitchedDiode::Gate::Held, kGatedEngines},
    {"Latching", models::SwitchedDiode::Gate::Latching, kGatedEngines},
});

static_assert(kKindCaps.size() == DevicePool::kNumKinds,
    "kKindCaps needs one row per DevicePool::StoredKind");

[[nodiscard]] constexpr const KindCaps&
kind_caps(DevicePool::StoredKind k) noexcept {
    return kKindCaps[static_cast<std::size_t>(k)];
}

/// Name of a stored kind, identical to the Python `StoredKind` enum
/// member, for refusals that must name the device kind.
[[nodiscard]] constexpr std::string_view
stored_kind_name(DevicePool::StoredKind k) noexcept {
    const auto i = static_cast<std::size_t>(k);
    return i < kKindCaps.size() ? kKindCaps[i].name : std::string_view{"Unknown"};
}

inline bool DevicePool::requires_newton() const noexcept {
    for (const auto& [branch_id, entry] : entries_) {
        if (kKindCaps[entry.index()].newton()) return true;
    }
    return false;
}

inline bool DevicePool::requires_static_refresh() const noexcept {
    for (const auto& [branch_id, entry] : entries_) {
        if (kKindCaps[entry.index()].cls == SolveClass::NewtonStatic) return true;
    }
    return false;
}

}  // namespace pulsim::pwl
