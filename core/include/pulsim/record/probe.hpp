#pragma once

// add-probes-and-recorders: a probe is one scalar expression over READINGS
// ("atoms"): `v(node)`, `v(a,b)`, `i(device)`, `p(device)`, written with
// the operators and functions of the circuit IR's parameter expressions
// (ir/expr.hpp), e.g. `v(dp) - v(dn)`, `v(out) * i(L1)`, `abs(i(D1))`.
//
// The atoms are cut out lexically (`v(` / `i(` / `p(` at an identifier
// boundary up to the matching `)`) and replaced by placeholders, and the
// rest is compiled by `ir::Expr` itself: there is one expression parser.
// Atom text is normalised (blanks removed), so `v( a , b )` and `v(a,b)`
// are the same reading. The caller resolves each atom to a value per
// sample (a state column, a node-voltage difference, a device law under
// the recorded mode) and passes the values in `atoms()` order.

#include "pulsim/ir/expr.hpp"
#include "pulsim/numeric/types.hpp"
#include "pulsim/pwl/device_readings.hpp"
#include "pulsim/pwl/pwl_branch_law.hpp"
#include "pulsim/stamping/branch_coord.hpp"

#include <cstdint>
#include <format>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace pulsim::record {

class Probe {
public:
    /// Compile `text`; throws std::invalid_argument naming the probe on a
    /// syntax error, an unknown function, a bare name that is not a
    /// reading, or an unbalanced reading.
    [[nodiscard]] static Probe compile(std::string_view text) {
        Probe p;
        p.text_ = std::string{text};
        std::string rewritten;
        rewritten.reserve(text.size());
        const auto who = std::format("probe \"{}\"", text);
        if (text.find("__a") != std::string_view::npos) {
            throw std::invalid_argument(std::format("{}: \"__a\" is reserved", who));
        }
        for (std::size_t i = 0; i < text.size();) {
            const char c = text[i];
            const bool boundary = i == 0 || !ident(text[i - 1]);
            if (boundary && (c == 'v' || c == 'i' || c == 'p')) {
                std::size_t j = i + 1;
                while (j < text.size() && (text[j] == ' ' || text[j] == '\t')) ++j;
                if (j < text.size() && text[j] == '(') {
                    const auto close = text.find(')', j);
                    if (close == std::string_view::npos) {
                        throw std::invalid_argument(std::format(
                            "{}: reading \"{}(\" has no ')'", who, c));
                    }
                    std::string atom{c};
                    atom += '(';
                    bool gap = false;  // a blank since the last kept character
                    for (std::size_t k = j + 1; k < close; ++k) {
                        const char ch = text[k];
                        if (ch == '(') {
                            throw std::invalid_argument(std::format(
                                "{}: a reading takes names, not expressions: \"{}\"",
                                who, text.substr(i, close + 1 - i)));
                        }
                        if (ch == ' ' || ch == '\t') { gap = true; continue; }
                        if (gap && ch != ',' && atom.back() != ',' && atom.back() != '(') {
                            throw std::invalid_argument(std::format(
                                "{}: a blank inside a name in \"{}\"", who,
                                text.substr(i, close + 1 - i)));
                        }
                        gap = false;
                        atom += ch;
                    }
                    atom += ')';
                    if (atom.size() == 3) {
                        throw std::invalid_argument(std::format(
                            "{}: empty reading \"{}()\"", who, c));
                    }
                    std::uint32_t k = 0;
                    while (k < p.atoms_.size() && p.atoms_[k] != atom) ++k;
                    if (k == p.atoms_.size()) p.atoms_.push_back(atom);
                    rewritten += std::format(" __a{} ", k);
                    i = close + 1;
                    continue;
                }
            }
            rewritten += c;
            ++i;
        }
        // a probe that IS one reading (`v(n)`) is read directly, not
        // through the expression (item 3: the per-step cost)
        p.plain_ = p.atoms_.size() == 1 &&
                   rewritten.find_first_not_of(' ') == rewritten.find("__a0") &&
                   rewritten.find_last_not_of(' ') == rewritten.find("__a0") + 3;
        p.expr_ = ir::Expr::compile(
            rewritten,
            [&](std::string_view n) -> std::optional<std::uint32_t> {
                if (n.size() < 4 || n.substr(0, 3) != "__a") return std::nullopt;
                std::uint32_t k = 0;
                for (const char d : n.substr(3)) {
                    if (d < '0' || d > '9') return std::nullopt;
                    k = k * 10 + static_cast<std::uint32_t>(d - '0');
                }
                if (k >= p.atoms_.size()) return std::nullopt;
                return k;
            },
            who);
        return p;
    }

    [[nodiscard]] const std::string& text() const noexcept { return text_; }
    /// The readings, normalised, in first-use order.
    [[nodiscard]] std::span<const std::string> atoms() const noexcept { return atoms_; }
    /// The probe's value from its readings (in `atoms()` order).
    [[nodiscard]] Real eval(std::span<const Real> atom_values) const {
        return plain_ ? atom_values[0] : expr_.eval(atom_values);
    }
    /// The probe is one reading, unchanged.
    [[nodiscard]] bool plain() const noexcept { return plain_; }
    /// The compiled expression (Param k = atom k; also for a plain probe).
    [[nodiscard]] std::span<const ir::Expr::Instr> program() const noexcept {
        return expr_.program();
    }

private:
    static bool ident(char c) noexcept {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_' ||
               (c >= '0' && c <= '9') || c == '.';
    }
    std::string text_;
    std::vector<std::string> atoms_;
    ir::Expr expr_;
    bool plain_ = false;
};

// ---------------------------------------------------------------------------
// add-probes-and-recorders 5.1: a probe NAME, resolved once against the
// circuit to one reading the kernel already has (no law of its own):
//   v(n)  v(a,b)       NodeVoltage / DiffVoltage: the stored node voltages
//   i(dev)             PinCurrent, the current `res.i` reads: a branch
//                      unknown (inductor, transformer winding, voltage
//                      source family, branch-form switch), the stamped law
//                      (pwl::LinearBranchLaw: resistor, PWL switch / diode
//                      under the row's mode, current sources, VCCS, CCCS,
//                      gyrator) or the static Newton law (pwl::static_reading)
//   i(dev.from|to)     the current INTO the device at that terminal
//   p(dev)             DevicePower: v(from,to) times the current into
//                      `from` (static Newton kinds: the law's own power)
//   sw.on              ModeBit of a PWL switch / diode (the recorded mask)
//   dev.channel        DeviceOutput: a channel of the device's recorded
//                      trace (`res.device_output`); evaluated by the caller
// A kind whose reading needs the committed charge (capacitor, nonlinear
// capacitor, Lauritzen diode, tailed IGBT) or a recorded trace compiles to
// Source::Recorded: it cannot be evaluated after the run from the state.

enum class ProbeKind : std::uint8_t {
    Unknown, NodeVoltage, DiffVoltage, PinCurrent, DevicePower, DeviceOutput, ModeBit,
};

/// One probe name, parsed (grammar only, no circuit): `target` is the node,
/// "a,b" or the device; `channel` the pin or channel ("" for i(dev) / p(dev)).
struct ProbeDecl {
    std::string name;
    ProbeKind kind = ProbeKind::Unknown;
    std::string target;
    std::string channel;
};

/// An unknown node, device, pin or channel (`part`), or a name outside the
/// grammar (`part` = "syntax"); `valid` lists the names that would resolve
/// when the set is small (pins, channels).
struct ProbeNameError : std::invalid_argument {
    std::string probe, part, token;
    std::vector<std::string> valid;
    ProbeNameError(std::string p, std::string w, std::string t, std::vector<std::string> v,
                   const std::string& msg)
        : std::invalid_argument(msg), probe(std::move(p)), part(std::move(w)),
          token(std::move(t)), valid(std::move(v)) {}
};

class ProbeSet {
public:
    enum class Source : std::uint8_t { None, Column, Linear, Static, Recorded };
    struct Entry {
        ProbeDecl decl;
        Source source = Source::None;
        Index a = -1, b = -1;     // nodes (v), or the branch's from / to
        Index branch = -1, column = -1;
        long bit = -1;            // mask bit of a mode device, else -1
        Real sign = 1;            // the reading's sign for this pin
        int pin = 0;
        pwl::LinearBranchLaw law{};
        pwl::LinearBranchLaw port1{};   // a gyrator's port 1 (its power)
        Index c = -1, d = -1;            // a gyrator's port-1 nodes
    };

    [[nodiscard]] static ProbeDecl parse(std::string_view text) {
        std::string t;
        for (const char c : text) if (c != ' ' && c != '\t') t += c;
        ProbeDecl d;
        d.name = t;
        auto bad = [&] {
            return ProbeNameError(t, "syntax", t, {}, std::format(
                "probe \"{}\": not a probe name (v(n), v(a,b), i(dev), i(dev.pin), "
                "p(dev), dev.channel, sw.on)", text));
        };
        if (t.size() > 3 && (t[0] == 'v' || t[0] == 'i' || t[0] == 'p') && t[1] == '('
            && t.back() == ')') {
            const std::string arg = t.substr(2, t.size() - 3);
            if (arg.empty() || arg.find_first_of("()") != std::string::npos) throw bad();
            const auto comma = arg.find(',');
            if (t[0] == 'v') {
                if (comma != std::string::npos && (comma == 0 || comma + 1 == arg.size()
                                                   || arg.find(',', comma + 1) != std::string::npos)) {
                    throw bad();
                }
                d.kind = comma == std::string::npos ? ProbeKind::NodeVoltage : ProbeKind::DiffVoltage;
                d.target = arg;
                return d;
            }
            if (comma != std::string::npos) throw bad();
            d.kind = t[0] == 'i' ? ProbeKind::PinCurrent : ProbeKind::DevicePower;
            const auto dot = arg.rfind('.');
            if (t[0] == 'i' && dot != std::string::npos && (arg.substr(dot + 1) == "from"
                                                            || arg.substr(dot + 1) == "to")) {
                d.target = arg.substr(0, dot);
                d.channel = arg.substr(dot + 1);
            } else {
                d.target = arg;
            }
            return d;
        }
        const auto dot = t.rfind('.');
        if (dot == std::string::npos || dot == 0 || dot + 1 == t.size()
            || t.find_first_of("(),") != std::string::npos) {
            throw bad();
        }
        d.target = t.substr(0, dot);
        d.channel = t.substr(dot + 1);
        d.kind = d.channel == "on" ? ProbeKind::ModeBit : ProbeKind::DeviceOutput;
        return d;
    }

    /// Resolve every name against the circuit (`B`: builder::CircuitBuilder,
    /// a template to keep the builder out of the recorders' includes).
    /// Throws ProbeNameError for an unknown node, device, pin or channel.
    template <class B>
    [[nodiscard]] static ProbeSet compile(const B& builder, std::span<const std::string> names) {
        std::vector<ProbeDecl> decls;
        for (const auto& n : names) decls.push_back(parse(n));
        return compile(builder, std::span<const ProbeDecl>{decls});
    }
    /// Already-parsed declarations: `res.i(name)` passes {i(name), PinCurrent,
    /// name} so a device name the grammar cannot spell ("R(load)", "X.to")
    /// still resolves whole.
    template <class B>
    [[nodiscard]] static ProbeSet compile(const B& builder, std::span<const ProbeDecl> decls) {
        ProbeSet ps;
        ps.graph_ = &builder.graph();
        ps.pool_ = &builder.pool();
        for (const auto& d : decls) ps.entries_.push_back(resolve(builder, d));
        return ps;
    }

    [[nodiscard]] std::span<const Entry> entries() const noexcept { return entries_; }
    /// Columns a stored row must have.
    [[nodiscard]] std::size_t state_size() const { return pool_->state_size(*graph_); }
    [[nodiscard]] bool needs_mode() const noexcept {
        for (const auto& e : entries_) if (e.bit >= 0) return true;
        return false;
    }

    /// The probes at one stored row (`x`, time `t`); `on(k)` is entry k's
    /// device mode in that row (read only for a mode device). Recorded and
    /// DeviceOutput entries are left untouched (the caller's).
    template <class On>
    void evaluate(const Vector& x, Real t, On&& on, std::span<Real> row) const {
        using stamping::read_node_voltage;
        for (std::size_t k = 0; k < entries_.size(); ++k) {
            const Entry& e = entries_[k];
            switch (e.decl.kind) {
            case ProbeKind::NodeVoltage: row[k] = read_node_voltage(x, e.a); break;
            case ProbeKind::DiffVoltage:
                row[k] = read_node_voltage(x, e.a) - read_node_voltage(x, e.b);
                break;
            case ProbeKind::ModeBit: row[k] = on(k) ? Real{1} : Real{0}; break;
            case ProbeKind::PinCurrent:
            case ProbeKind::DevicePower: {
                if (e.source == Source::Recorded || e.source == Source::None) break;
                const bool pw = e.decl.kind == ProbeKind::DevicePower;
                if (e.source == Source::Static) {
                    pwl::DeviceReading d;
                    if (!pwl::static_reading(*graph_, *pool_, x, e.branch, d)) break;
                    // the branch's `to` terminal carries -(current into from)
                    row[k] = pw ? d.power : (e.pin == 0 ? d.i_pin[0] : -d.i_pin[0]);
                    break;
                }
                const Real i = e.source == Source::Column
                                   ? x[e.column]
                                   : e.law.i(x, e.bit >= 0 && on(k), t);
                // `sign` turns the reading into the current INTO `from`
                // (into the pin for i(dev.pin)); i(dev) keeps res.i's sign
                if (pw && e.c >= 0) {   // a gyrator: both ports, v_1·i_1 + v_2·i_2
                    row[k] = (read_node_voltage(x, e.c) - read_node_voltage(x, e.d)) * e.port1.i(x, false, t)
                             + (read_node_voltage(x, e.a) - read_node_voltage(x, e.b)) * i;
                } else if (pw) {
                    row[k] = (read_node_voltage(x, e.a) - read_node_voltage(x, e.b)) * (e.sign * i);
                } else {
                    row[k] = e.decl.channel.empty() ? i
                                                    : (e.pin == 0 ? e.sign * i : -(e.sign * i));
                }
                break;
            }
            default: break;
            }
        }
    }

    /// Whole-trajectory rules of entry k's column (n rows at `t`): a
    /// waveform source's jump rows read their left limit when the result
    /// keeps event limits; a mode device's unsolved rows (its current and
    /// power) hold the next solved row (`unsolved` may be null). The kernel's own rules
    /// (LinearBranchLaw::to_left_limits / hold_unsolved), not copies.
    void finish(std::size_t k, const Real* t, std::size_t n, bool left_limits,
                const char* unsolved, Real* col) const {
        const Entry& e = entries_[k];
        if (e.source != Source::Linear) return;
        if (left_limits && e.decl.kind == ProbeKind::PinCurrent && e.decl.channel.empty()) {
            e.law.to_left_limits(t, n, col);
        }
        if (unsolved != nullptr && e.bit >= 0) pwl::LinearBranchLaw::hold_unsolved(unsolved, n, col);
    }

private:
    template <class B>
    static Entry resolve(const B& builder, ProbeDecl d) {
        Entry e;
        auto node = [&](const std::string& n) -> Index {
            try {
                return builder.node_id_of(n);
            } catch (const std::exception&) {
                throw ProbeNameError(d.name, "node", n, {}, std::format(
                    "probe \"{}\": no node \"{}\"", d.name, n));
            }
        };
        if (d.kind == ProbeKind::NodeVoltage) { e.a = node(d.target); e.decl = std::move(d); return e; }
        if (d.kind == ProbeKind::DiffVoltage) {
            const auto c = d.target.find(',');
            e.a = node(d.target.substr(0, c));
            e.b = node(d.target.substr(c + 1));
            e.decl = std::move(d);
            return e;
        }
        auto branch_of = [&](const std::string& n) -> Index {
            try { return builder.branch_id_of(n); } catch (const std::exception&) { return -1; }
        };
        e.branch = branch_of(d.target);
        if (const auto dot = d.target.rfind('.');
            e.branch < 0 && d.kind == ProbeKind::PinCurrent && dot != std::string::npos
            && branch_of(d.target.substr(0, dot)) >= 0) {
            throw ProbeNameError(d.name, "pin", d.target.substr(dot + 1), {"from", "to"},
                                 std::format("probe \"{}\": no pin \"{}\" (a branch has "
                                             "\"from\" and \"to\")", d.name,
                                             d.target.substr(dot + 1)));
        }
        if (e.branch < 0) {
            throw ProbeNameError(d.name, "device", d.target, {}, std::format(
                "probe \"{}\": no device \"{}\"", d.name, d.target));
        }
        const auto& g = builder.graph();
        const auto& pool = builder.pool();
        e.a = g.branch(e.branch).from;
        e.b = g.branch(e.branch).to;
        e.pin = d.channel == "to" ? 1 : 0;
        using SK = pwl::DevicePool::StoredKind;
        const bool reg = pool.is_registered(e.branch);
        const bool mode = reg && (pool.kind_of(e.branch) == SK::Switch
                                  || pool.kind_of(e.branch) == SK::Diode);
        if (d.kind == ProbeKind::ModeBit) {
            if (!mode) {
                throw ProbeNameError(d.name, "channel", "on", {}, std::format(
                    "probe \"{}\": \"{}\" is not a PWL switch or diode (no mode bit)",
                    d.name, d.target));
            }
            e.bit = pwl::PwlBranchLaw::of(g, pool, e.branch).bit;
            e.decl = std::move(d);
            return e;
        }
        if (d.kind == ProbeKind::DeviceOutput) {   // the caller's recorded trace
            e.source = Source::Recorded;
            e.decl = std::move(d);
            return e;
        }
        // PinCurrent / DevicePower: the reading res.i takes, in its order
        if (pool.is_inductor(e.branch)) {
            e.source = Source::Column;
            e.column = pool.branch_var_id_for_inductor(e.branch, g);
        } else if (pool.is_voltage_source(e.branch)) {
            e.source = Source::Column;
            e.column = pool.branch_var_id_for_source(e.branch, g);
        } else if (pool.branch_var_id_for_switch(e.branch, g) >= 0) {
            e.source = Source::Column;
            e.column = pool.branch_var_id_for_switch(e.branch, g);
        } else if (pwl::LinearBranchLaw::of(g, pool, e.branch, 2, e.law)) {
            e.source = Source::Linear;
            if (mode) e.bit = e.law.pwl.bit;
            e.sign = e.law.into_from();
            const auto k = pool.kind_of(e.branch);
            if (k == SK::Gyrator) {
                (void)pwl::LinearBranchLaw::of(g, pool, e.branch, 1, e.port1);
                std::tie(e.c, e.d) = pool.control_nodes(e.branch);
            }
            if (k == SK::Gyrator && !d.channel.empty()) {
                throw ProbeNameError(d.name, "pin", d.channel, {}, std::format(
                    "probe \"{}\": a gyrator's ports are read with res.i(name, port=)",
                    d.name));
            }
        } else if (reg && !(pool.kind_of(e.branch) == SK::IgbtLevel1
                            && models::IgbtLevel1::has_tail(pool.igbt_level1_params(e.branch)))
                   && [&] {
                          pwl::DeviceReading r;
                          Vector x0 = Vector::Zero(static_cast<Index>(pool.state_size(g)));
                          return pwl::static_reading(g, pool, x0, e.branch, r);
                      }()) {
            e.source = Source::Static;
        } else {
            e.source = Source::Recorded;   // needs the committed charge / a trace
        }
        e.decl = std::move(d);
        return e;
    }

    const topology::Graph* graph_ = nullptr;
    const pwl::DevicePool* pool_ = nullptr;
    std::vector<Entry> entries_;
};

/// add-probes-and-recorders 7.4: declare `name` on the circuit (`B`:
/// builder::CircuitBuilder) after resolving it against the devices it has
/// now; a name the grammar or the circuit rejects throws ProbeNameError
/// and declares nothing. Returns the stored (blank-free) name.
template <class B>
std::string declare_probe(B& builder, std::string_view name) {
    const ProbeDecl d = ProbeSet::parse(name);
    (void)ProbeSet::compile(builder, std::span<const ProbeDecl>{&d, 1});
    builder.declare_probe(d.name);
    return d.name;
}

}  // namespace pulsim::record
