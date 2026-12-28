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
#include <vector>

namespace pulsim::ir {

/// The through unit of a domain: what `i(dev)` of a device in it reports
/// (a thermal "current" is a heat flow, a magnetic one the flux rate).
[[nodiscard]] constexpr std::string_view through_unit(Domain d) noexcept {
    switch (d) {
        case Domain::Electrical: return "A";
        case Domain::Thermal:    return "W";
        case Domain::Mechanical: return "N\xc2\xb7m";   // N·m (UTF-8)
        case Domain::Magnetic:   return "V";
    }
    return "A";
}

/// Units of the readings of one circuit (`b`: the run's builder).
class UnitTable {
public:
    explicit UnitTable(const builder::CircuitBuilder& b)
        : b_(b), dom_(Circuit::resolve_domains_(b)) {}

    /// Across unit of node `i` (ground: V).
    [[nodiscard]] std::string_view node_unit(Index i) const {
        return i < 0 ? std::string_view{"V"} : dom_.unit[static_cast<std::size_t>(i)];
    }
    [[nodiscard]] Domain node_domain(Index i) const {
        return i < 0 ? Domain::Electrical : dom_.domain[static_cast<std::size_t>(i)];
    }
    /// Domain of a branch: that of its first non-ground pin.
    [[nodiscard]] Domain branch_domain(Index bi) const {
        const auto& br = b_.graph().branch(bi);
        return node_domain(br.from >= 0 ? br.from : br.to);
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
                out[static_cast<std::size_t>(col)] = through_unit(branch_domain(bi));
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
            if (const Index n = find_node_(text); n != kNoNode) return std::string{node_unit(n)};
            if (const Index bi = find_branch_(text); bi >= 0) {
                return std::string{through_unit(branch_domain(bi))};
            }
        }
        record::ProbeDecl d;
        try {
            d = record::ProbeSet::parse(text);
        } catch (const record::ProbeNameError&) {
            if (several_readings_(text)) {
                throw std::invalid_argument(std::format(
                    "res.unit(\"{}\"): an expression of several readings has no one unit "
                    "(products of units are not computed); ask for each reading", text));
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
            case K::PinCurrent: return std::string{through_unit(branch_domain(e.branch))};
            case K::DevicePower: return "W";
            case K::ModeBit: return "1";
            case K::DeviceOutput:
                if (d.channel == "power") return "W";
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
    [[nodiscard]] Index find_node_(const std::string& n) const {
        try { return b_.node_id_of(n); } catch (const std::exception&) { return kNoNode; }
    }
    [[nodiscard]] Index find_branch_(const std::string& n) const {
        try { return b_.branch_id_of(n); } catch (const std::exception&) { return -1; }
    }
    [[nodiscard]] static bool several_readings_(const std::string& t) {
        int n = 0;
        for (std::size_t k = 0; k + 1 < t.size(); ++k) {
            const bool start = k == 0 || !(std::isalnum(static_cast<unsigned char>(t[k - 1]))
                                           || t[k - 1] == '_');
            if (start && t[k + 1] == '(' && (t[k] == 'v' || t[k] == 'i' || t[k] == 'p')) ++n;
        }
        return n >= 2 || t.find_first_of("+*/") != std::string::npos
               || (n == 1 && t.front() == '-');
    }

    const builder::CircuitBuilder& b_;
    Circuit::Domains dom_;
};

}  // namespace pulsim::ir
