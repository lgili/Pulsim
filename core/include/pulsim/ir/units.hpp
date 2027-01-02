#pragma once

// add-variable-nominal-and-units phase 1: the unit of a reading on a result.
// Read from the circuit's domain tables when asked (`res.unit`,
// `res.state_units`); nothing here runs during a simulation.

#include "pulsim/builder/circuit_builder.hpp"
#include "pulsim/ir/circuit.hpp"
#include "pulsim/record/probe.hpp"

#include <cctype>
#include <format>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace pulsim::ir {

/// The unknown marker: a reading whose unit the circuit does not establish
/// (a wrong unit is worse than none).
inline constexpr std::string_view kUnknownUnit = "?";

/// The through unit that goes with an across unit: what `i(dev)` of a
/// device on such a node reports (a thermal "current" is a heat flow, a
/// magnetic one the flux rate, a 1 F capacitor on a flux node dpsi/dt, one
/// on an angle node the speed). Anything else: unknown.
[[nodiscard]] constexpr std::string_view through_of(std::string_view across) noexcept {
    if (across == "V") return "A";
    if (across == "degC") return "W";
    if (across == "rad/s") return "N\xc2\xb7m";   // N·m (UTF-8)
    if (across == "A") return "V";                  // magnetic: MMF -> flux rate
    if (across == "rad") return "rad/s";
    if (across == "V*s") return "V";
    return kUnknownUnit;
}

/// across x through: W for the power pairs, the product otherwise (a
/// thermal "power" dT*Q is degC*W, not a power), unknown if either is.
[[nodiscard]] inline std::string power_of(std::string_view a, std::string_view t) {
    if (a == kUnknownUnit || t == kUnknownUnit) return std::string{kUnknownUnit};
    if ((a == "V" && t == "A") || (a == "A" && t == "V") || (a == "rad/s" && t == through_of("rad/s"))) {
        return "W";
    }
    return std::format("{}*{}", a, t);
}

/// Units of the readings of one circuit (`b`: the run's builder).
class UnitTable {
public:
    explicit UnitTable(const builder::CircuitBuilder& b)
        : b_(b), dom_(Circuit::resolve_domains_(b, true)) {}

    /// Across unit of node `i` (ground: V).
    [[nodiscard]] std::string_view node_unit(Index i) const {
        return i < 0 ? std::string_view{"V"} : dom_.unit[static_cast<std::size_t>(i)];
    }
    [[nodiscard]] Domain node_domain(Index i) const {
        return i < 0 ? Domain::Electrical : dom_.domain[static_cast<std::size_t>(i)];
    }
    /// Across unit of a branch: that of its first non-ground pin.
    [[nodiscard]] std::string_view branch_across(Index bi) const {
        const auto& br = b_.graph().branch(bi);
        if (br.from >= 0 && br.to >= 0 && node_unit(br.from) != node_unit(br.to)) {
            return kUnknownUnit;   // between two units (v(a,b) refuses it too)
        }
        return node_unit(br.from >= 0 ? br.from : br.to);
    }
    /// Through unit of a branch; an external device with internal unknowns
    /// carries one of them on each of its branches: unknown.
    [[nodiscard]] std::string_view branch_through(Index bi) const {
        if (const auto* x = xdev_of_(bi); x && x->inst->model().d().n_internal > 0) {
            return kUnknownUnit;
        }
        return through_of(branch_across(bi));
    }
    /// Unit of p(dev): an external device's is its pins' power (its trace's).
    [[nodiscard]] std::string branch_power(Index bi) const {
        const auto a = branch_across(bi);
        return power_of(a, xdev_of_(bi) ? through_of(a) : branch_through(bi));
    }
    /// (across, through) of every branch, by branch id (the loss summary's).
    [[nodiscard]] std::vector<std::pair<std::string, std::string>> branch_units() const {
        const auto nb = b_.graph().num_branches();
        std::vector<std::pair<std::string, std::string>> out;
        out.reserve(static_cast<std::size_t>(nb));
        for (Index bi = 0; bi < nb; ++bi) {
            out.emplace_back(std::string{branch_across(bi)}, std::string{branch_through(bi)});
        }
        return out;
    }

    /// One unit per state column: nodes (across), then the branch currents
    /// of sources, inductors and branch-form switches (through).
    [[nodiscard]] std::vector<std::string> state_units() const {
        const auto& g = b_.graph();
        const auto& pool = b_.pool();
        std::vector<std::string> out(static_cast<std::size_t>(pool.state_size(g)));
        for (Index i = 0; i < g.num_nodes(); ++i) out[static_cast<std::size_t>(i)] = node_unit(i);
        for (Index bi = 0; bi < g.num_branches(); ++bi) {
            Index col = -1;
            if (pool.is_inductor(bi)) col = pool.branch_var_id_for_inductor(bi, g);
            else if (pool.is_voltage_source(bi)) col = pool.branch_var_id_for_source(bi, g);
            else col = pool.branch_var_id_for_switch(bi, g);
            if (col >= 0 && static_cast<std::size_t>(col) < out.size()) {
                out[static_cast<std::size_t>(col)] = branch_through(bi);
            }
        }
        return out;
    }

    /// Unit of `probe`: v(n), v(a,b), i(dev), i(dev.pin), p(dev), sw.on
    /// ("1"), dev.power, or a bare node (across) / device (through) name.
    /// Throws std::invalid_argument (ValueError) for a difference across
    /// domains, an expression of several readings or a channel whose unit
    /// is the device's own; record::ProbeNameError for an unknown name.
    [[nodiscard]] std::string probe_unit(std::string_view probe) const {
        const std::string text{probe};
        if (text.find('(') == std::string::npos) {   // a bare node or device name
            const Index n = find_node_(text);
            const Index bi = find_branch_(text);
            if (n != kNoNode && bi >= 0) {
                throw std::invalid_argument(std::format(
                    "res.unit(\"{0}\"): \"{0}\" is both a node and a device; ask for "
                    "\"v({0})\" ({1}) or \"i({0})\" ({2})", text, node_unit(n),
                    branch_through(bi)));
            }
            if (n != kNoNode) return std::string{node_unit(n)};
            if (bi >= 0) return std::string{branch_through(bi)};
        }
        record::ProbeDecl d;
        try {
            d = record::ProbeSet::parse(text);
        } catch (const record::ProbeNameError&) {
            if (const int n = readings_(text); n >= 2) {
                throw std::invalid_argument(std::format(
                    "res.unit(\"{}\"): an expression of several readings has no one unit "
                    "(products of units are not computed); ask for each reading", text));
            } else if (n == 1) {
                throw std::invalid_argument(std::format(
                    "res.unit(\"{}\"): an expression is not a probe (res[...] does not "
                    "read it either); ask for the reading itself", text));
            }
            throw;
        }
        using K = record::ProbeKind;
        // unknown names are refused here, as res[probe] refuses them
        const auto ps = record::ProbeSet::compile(b_, std::span<const record::ProbeDecl>{&d, 1});
        const auto& e = ps.entries()[0];
        switch (d.kind) {
            case K::NodeVoltage: return std::string{node_unit(e.a)};
            case K::DiffVoltage: {
                if (e.a < 0 || e.b < 0) return std::string{node_unit(e.a < 0 ? e.b : e.a)};
                if (node_domain(e.a) != node_domain(e.b) || node_unit(e.a) != node_unit(e.b)) {
                    const auto c = d.target.find(',');
                    throw std::invalid_argument(std::format(
                        "res.unit(\"{}\"): node \"{}\" is {} ({}) and node \"{}\" is {} ({}); "
                        "a difference across them has no unit", text,
                        d.target.substr(0, c), domain_name(node_domain(e.a)), node_unit(e.a),
                        d.target.substr(c + 1), domain_name(node_domain(e.b)), node_unit(e.b)));
                }
                return std::string{node_unit(e.a)};
            }
            case K::PinCurrent: return std::string{branch_through(e.branch)};
            case K::DevicePower: return branch_power(e.branch);
            case K::ModeBit: return "1";
            case K::DeviceOutput:
                if (d.channel == "power" && machine_phase_(e.branch)) {
                    return branch_power(e.branch);   // res.device_output reads it from the state
                }
                if (d.channel == "power") {   // a recorded external device's trace only
                    if (const auto* x = xdev_of_(e.branch); x && x->record) {
                        return branch_power(e.branch);
                    }
                    throw std::invalid_argument(std::format(
                        "res.unit(\"{}\"): \"{}\" has no power channel (res[...] refuses it "
                        "too: only an external device added with record=True has one); "
                        "its power is p({})", text, d.target, d.target));
                }
                throw std::invalid_argument(std::format(
                    "res.unit(\"{}\"): the unit of channel \"{}\" is the device's own; "
                    "res.unit knows v(), i(), p(), sw.on, dev.power and node / device names",
                    text, d.channel));
            case K::Unknown: break;
        }
        throw std::invalid_argument(std::format("res.unit(\"{}\"): not a probe name", text));
    }

private:
    static constexpr Index kNoNode = -2;
    /// The external device `bi` belongs to (any of its branches), or null.
    [[nodiscard]] const pwl::DevicePool::ExternalDeviceParams* xdev_of_(Index bi) const {
        const auto& pool = b_.pool();
        for (const Index x : pool.external_device_branches()) {
            const auto& p = pool.external_device_params(x);
            for (const Index y : p.branches) {
                if (y == bi) return &p;
            }
        }
        return nullptr;
    }
    /// A PMSM / induction-machine phase branch: res.device_output reads its
    /// power from the state (no record needed).
    [[nodiscard]] bool machine_phase_(Index bi) const {
        const auto& pool = b_.pool();
        for (const auto& m : pool.pmsm_mna_machines()) {
            for (const Index y : m.branch_id) if (y == bi) return true;
        }
        for (const auto& m : pool.induction_machines()) {
            for (const Index y : m.branch_id) if (y == bi) return true;
        }
        return false;
    }
    [[nodiscard]] Index find_node_(const std::string& n) const {
        try { return b_.node_id_of(n); } catch (const std::exception&) { return kNoNode; }
    }
    [[nodiscard]] Index find_branch_(const std::string& n) const {
        try { return b_.branch_id_of(n); } catch (const std::exception&) { return -1; }
    }
    /// How many v( / i( / p( readings an expression holds.
    [[nodiscard]] static int readings_(const std::string& t) {
        int n = 0;
        for (std::size_t k = 0; k + 1 < t.size(); ++k) {
            const bool start = k == 0 || !(std::isalnum(static_cast<unsigned char>(t[k - 1]))
                                           || t[k - 1] == '_');
            if (start && t[k + 1] == '(' && (t[k] == 'v' || t[k] == 'i' || t[k] == 'p')) ++n;
        }
        return n;
    }

    const builder::CircuitBuilder& b_;
    Circuit::Domains dom_;
};

}  // namespace pulsim::ir
