#pragma once

// =============================================================================
// Pulsim — Layer 6 V0: CircuitBuilder (high-level circuit construction)
// =============================================================================
//
// `pulsim-v2-builder-api` Phase 1.
//
// User-facing wrapper that hides the two-object `Graph +
// DevicePool` split. The builder accepts string node names,
// SI-unit parameter values, and named devices; internally it
// auto-tracks indices, dispatches to the kernel's `add_branch`
// + `pool.add_*` methods, and exposes `graph()` / `pool()`
// const-refs for `PwlStateSpaceCache` and `run_transient`.
//
// Design constraints:
//   * Pure additive wrapper. NO numerical work.
//   * Header-only (consistent with the rest of v2).
//   * No exceptions on duplicate device names (V0 — V1 may
//     add validation).
//   * "gnd" / "GND" / "0" all map to `Graph::ground()`.
//   * Case-sensitive for non-ground names.

#include "pulsim/models/capacitor.hpp"
#include "pulsim/models/gapped_core.hpp"
#include "pulsim/models/jiles_atherton.hpp"
#include "pulsim/models/current_source.hpp"
#include "pulsim/models/ideal_diode.hpp"
#include "pulsim/models/inductor.hpp"
#include "pulsim/models/igbt_level1.hpp"
#include "pulsim/models/mosfet_level1.hpp"
#include "pulsim/models/power_mosfet.hpp"
#include "pulsim/models/power_mosfet_device.hpp"
#include "pulsim/models/vcvs.hpp"
#include "pulsim/models/controlled_sources.hpp"
#include "pulsim/models/pulse_voltage_source.hpp"
#include "pulsim/models/pwm_voltage_source.hpp"
#include "pulsim/models/sine_voltage_source.hpp"
#include "pulsim/models/resistor.hpp"
#include "pulsim/models/transformer.hpp"
#include "pulsim/models/voltage_source.hpp"
#include "pulsim/ir/expr.hpp"
#include "pulsim/ir/fields.hpp"
#include "pulsim/numeric/dense.hpp"
#include "pulsim/numeric/types.hpp"
#include "pulsim/pwl/charge_projection.hpp"
#include "pulsim/pwl/device_pool.hpp"
#include "pulsim/xdev/checks.hpp"
#include "pulsim/pwl/preflight.hpp"
#include "pulsim/sim/error.hpp"
#include "pulsim/topology/graph.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <format>
#include <functional>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace pulsim::ir { class Circuit; struct YamlIo; }

namespace pulsim::builder {

class CircuitBuilder {
public:
    CircuitBuilder() = default;
    CircuitBuilder(CircuitBuilder&&) = default;
    CircuitBuilder& operator=(CircuitBuilder&&) = default;

    /// Deliberate deep copy (add-immutable-circuit-ir). The copy
    /// constructor stays private so a builder is never copied by
    /// accident (pybind, pass-by-value); `ir::Circuit` and a run's own
    /// regularised circuit are built from clones.
    [[nodiscard]] CircuitBuilder clone() const { return CircuitBuilder(*this); }

    /// Immutable snapshot of this builder (`ir/circuit.hpp`); the
    /// builder can keep being edited. Defined in `ir/circuit.hpp`.
    [[nodiscard]] ir::Circuit build() const;

    /// Set one value field in place: `set_value("R1.R", 2.0)`. Fields
    /// come from the kind's row of `ir::kKindFields`; the new value
    /// must satisfy the field's bound. Values the pool keeps twice (a
    /// PMSM's machine record, a coupled inductor's self-inductance) are
    /// re-derived, so the result equals rebuilding with the new literal.
    /// Refuses, naming device and field: an unknown device or field, an
    /// out-of-bound value, and a power-MOSFET composite (its element
    /// values are derived from the datasheet record).
    /// A field bound to a parameter literal becomes a literal again.
    void set_value(std::string_view device_dot_field, Real value) {
        set_value_("set_value", device_dot_field, value);
    }

    // ---- add-immutable-circuit-ir group 6: named parameters --------
    /// A field driven by a parameter: branch, field index in the kind's
    /// row of `ir::kKindFields`, parameter index.
    struct ParamBinding {
        Index branch;
        std::uint16_t field;
        std::uint32_t param;
    };

    /// Declare a named parameter: `param("Lbase", 1e-3, "H")`. Bind
    /// fields to it with `bind_param` (Python: pass it to any `add_*`
    /// in place of a number); `Circuit::with_params` re-values it.
    ir::Parameter param(std::string_view name, Real value,
                        std::string_view unit = {},
                        std::optional<Real> lo = std::nullopt,
                        std::optional<Real> hi = std::nullopt) {
        const auto full = declare_name_(std::format("param(\"{}\")", name), name);
        lo = param_bound_(name, "lo", lo);
        hi = param_bound_(name, "hi", hi);
        ir::Parameter p{full, value, std::string{unit}, lo, hi, {}, cur_scope_};
        check_param_(p, value);
        params_.push_back(p);
        exprs_.emplace_back();
        return p;
    }

    /// A parameter defined by an expression over the parameters declared
    /// before it (`ir/expr.hpp`): `param_expr("L2", "2*Lbase")`. It
    /// re-evaluates whenever one of its inputs is set; it cannot be set
    /// itself.
    ir::Parameter param_expr(std::string_view name, std::string_view text,
                             std::string_view unit = {},
                             std::optional<Real> lo = std::nullopt,
                             std::optional<Real> hi = std::nullopt) {
        const auto who = std::format("param(\"{}\")", name);
        const auto full = declare_name_(who, name);
        lo = param_bound_(name, "lo", lo);
        hi = param_bound_(name, "hi", hi);
        auto e = ir::Expr::compile(text, [&](std::string_view n) {
            // as YAML refuses it: an outer `Ron` is not read by an inner `Ron`
            if (n == name) {
                throw std::invalid_argument(std::format(
                    "parameter \"{}\": its expression depends on itself ({} -> {})",
                    full, name, name));
            }
            return lookup_param(n);
        }, who);
        std::vector<Real> vals;
        for (const auto& q : params_) vals.push_back(q.value);
        const Real v = e.eval(vals);
        if (!std::isfinite(v)) {
            throw std::invalid_argument(std::format(
                "{}: expression \"{}\" evaluates to {}", who, text, v));
        }
        ir::Parameter p{full, v, std::string{unit}, lo, hi, std::string{text}, cur_scope_};
        check_param_(p, v);
        params_.push_back(p);
        exprs_.push_back(std::move(e));
        return p;
    }

    [[nodiscard]] std::span<const ir::Parameter> parameters() const noexcept {
        return params_;
    }
    [[nodiscard]] std::span<const ParamBinding> param_bindings() const noexcept {
        return bindings_;
    }

    // ---- add-immutable-circuit-ir group 8: scopes --------------------
    /// Open scope `path` ('/'-separated, relative to the open scope),
    /// creating its segments; `kind` names the subsystem definition it
    /// instantiates. Parameters declared until `close_scope()` belong to
    /// it, and expressions look names up from it outward (a name in an
    /// inner scope shadows an outer one). Names of devices and nodes are
    /// not rewritten here: a scope's members are the elements whose
    /// flattened name starts with its path (`scope_of`), which is what
    /// `define_subsystem` and the YAML `subsystems` produce. A path whose
    /// last segment already instantiated a definition is refused.
    std::uint32_t open_scope(std::string_view path, std::string_view kind = {}) {
        auto bad = [&](std::string_view why) {
            throw std::invalid_argument(std::format("scope(\"{}\"): {}", path, why));
        };
        if (path.empty() || path.front() == '/' || path.back() == '/' ||
            path.find("//") != std::string_view::npos) {
            bad("a scope path is one or more non-empty names separated by '/'");
        }
        std::uint32_t at = cur_scope_;
        for (std::size_t pos = 0;;) {
            const auto slash = path.find('/', pos);
            const bool last = slash == std::string_view::npos;
            const auto seg = path.substr(pos, last ? std::string_view::npos : slash - pos);
            std::string full = at == 0 ? std::string{seg}
                                       : std::format("{}/{}", scopes_[at - 1].path, seg);
            auto it = scope_index_.find(full);
            if (it == scope_index_.end()) {
                scopes_.push_back(ir::Scope{std::string{seg}, at,
                                            last ? std::string{kind} : std::string{}, full});
                it = scope_index_.emplace(std::move(full),
                                          static_cast<std::uint32_t>(scopes_.size())).first;
            } else if (last && !kind.empty()) {
                auto& sc = scopes_[it->second - 1];
                if (!sc.kind.empty()) {
                    bad(std::format("the path is already used by an instance of \"{}\"; "
                                    "instance paths must be unique", sc.kind));
                }
                sc.kind = std::string{kind};
            }
            at = it->second;
            if (last) break;
            pos = slash + 1;
        }
        scope_stack_.push_back(cur_scope_);
        cur_scope_ = at;
        return at;
    }

    /// Return to the scope that was open before the last `open_scope`.
    void close_scope() {
        if (scope_stack_.empty()) {
            throw std::logic_error("close_scope: no scope is open");
        }
        cur_scope_ = scope_stack_.back();
        scope_stack_.pop_back();
    }

    [[nodiscard]] std::span<const ir::Scope> scopes() const noexcept { return scopes_; }
    [[nodiscard]] std::uint32_t current_scope() const noexcept { return cur_scope_; }
    /// Path of scope `id` ("" for the root).
    [[nodiscard]] std::string_view scope_path(std::uint32_t id) const {
        return id == 0 ? std::string_view{} : std::string_view{scopes_.at(id - 1).path};
    }
    /// `local` as named in the open scope: "leg_a/sm17/C".
    [[nodiscard]] std::string scoped_name(std::string_view local) const {
        return cur_scope_ == 0 ? std::string{local}
                               : std::format("{}/{}", scopes_[cur_scope_ - 1].path, local);
    }
    /// "gnd" / "GND" / "0": ground, in every scope (never prefixed).
    [[nodiscard]] static constexpr bool is_ground_name(std::string_view n) noexcept {
        return is_ground_alias_(n);
    }
    /// The scope an element named `name` belongs to: the deepest scope
    /// whose path followed by '/' prefixes it (0 = the root).
    [[nodiscard]] std::uint32_t scope_of(std::string_view name) const {
        for (auto pos = name.rfind('/'); pos != std::string_view::npos && pos > 0;
             pos = name.rfind('/', pos - 1)) {
            if (const auto it = scope_index_.find(name.substr(0, pos));
                it != scope_index_.end()) {
                return it->second;
            }
        }
        return 0;
    }
    /// Parameter `name` as an expression in the open scope sees it: the
    /// open scope first, then each enclosing scope, then the root.
    [[nodiscard]] std::optional<std::uint32_t> lookup_param(std::string_view name) const {
        for (std::uint32_t s = cur_scope_;; s = scopes_[s - 1].parent) {
            const auto i = s == 0 ? find_param_(name)
                                  : find_param_(std::format("{}/{}", scopes_[s - 1].path, name));
            if (i != kNoParam_) return static_cast<std::uint32_t>(i);
            if (s == 0) return std::nullopt;
        }
    }

    /// Drive field `device_dot_field` by parameter `name`: the field
    /// takes the parameter's value now and on every `set_param`.
    void bind_param(std::string_view device_dot_field, std::string_view name) {
        const auto pi = require_param_("bind_param", name);
        if (const auto dot = device_dot_field.rfind('.');
            dot != std::string_view::npos) {
            const auto hit = branch_index_.find(device_dot_field.substr(0, dot));
            const auto field = device_dot_field.substr(dot + 1);
            if (hit != branch_index_.end() && pool_.is_branch_form(hit->second) &&
                field != "V_th" && field != "V_f" && field != "g_on" &&
                field != "g_off") {
                throw std::invalid_argument(std::format(
                    "bind_param(\"{}\"): device \"{}\" is in branch form; a "
                    "parameter drives its g_on (as R_on = 1/g_on), g_off, V_th "
                    "or V_f, not {} (set it with with_value / set_value)",
                    device_dot_field, device_dot_field.substr(0, dot), field));
            }
        }
        const auto r = resolve_field_("bind_param", device_dot_field);
        const Real v = params_[pi].value;
        if (branch_rate_field_(r)) {
            // a branch-form g_on drives R_on = 1/g_on (g_on = inf: R_on = 0),
            // g_off may be 0: the branch form's own checks, not the table's
            auto params = pool_.params_of(r.branch);
            Real R_on = pool_.branch_R_on(r.branch);
            set_branch_rate_("bind_param", device_dot_field, params, r, v, R_on);
            pool_.params_of_mut(r.branch) = std::move(params);
            pool_.set_branch_form(r.branch, R_on);
            unbind_(r.branch, r.field);
            bindings_.push_back(ParamBinding{r.branch, r.field,
                                             static_cast<std::uint32_t>(pi)});
            return;
        }
        if (!ir::within(r.spec->bound, v)) {
            throw std::invalid_argument(std::format(
                "bind_param(\"{}\"): field {} of device \"{}\" must be {} "
                "(parameter \"{}\" is {})", device_dot_field, r.spec->name,
                graph_.branch_name(r.branch), ir::bound_text(r.spec->bound),
                name, v));
        }
        apply_field_(r, v, "bind_param", device_dot_field);
        unbind_(r.branch, r.field);
        bindings_.push_back(ParamBinding{r.branch, r.field,
                                         static_cast<std::uint32_t>(pi)});
    }

    /// Re-value parameter `name` and every field bound to it. All bounds
    /// (the parameter's and each driven field's) are checked before
    /// anything changes.
    void set_param(std::string_view name, Real value) {
        const std::pair<std::string_view, Real> one{name, value};
        set_params(std::span{&one, 1});
    }

    /// `set_param` for several parameters at once: every literal is set
    /// first, then the expressions are evaluated and every bound checked
    /// once, so the order of `values` does not matter (D = Ton / T moved
    /// with both). All, or nothing.
    void set_params(std::span<const std::pair<std::string_view, Real>> values) {
        if (values.empty()) return;
        std::vector<Real> vals;
        for (const auto& q : params_) vals.push_back(q.value);
        std::vector<char> moved(params_.size(), 0);
        std::size_t first = params_.size();
        for (const auto& [name, value] : values) {
            const auto pi = require_param_("set_param", name);
            if (!params_[pi].expr.empty()) {
                throw std::invalid_argument(std::format(
                    "set_param: \"{}\" is defined by the expression \"{}\"; set "
                    "the parameters it reads", name, params_[pi].expr));
            }
            check_param_(params_[pi], value);
            vals[pi] = value;
            moved[pi] = 1;
            first = std::min(first, pi);
        }
        const auto name = values.front().first;
        const auto value = values.front().second;
        // Expressions read only parameters declared before them: one
        // forward pass re-evaluates them all.
        for (std::size_t j = first + 1; j < params_.size(); ++j) {
            if (params_[j].expr.empty()) continue;
            const Real x = exprs_[j].eval(vals);
            if (!std::isfinite(x)) {
                throw std::invalid_argument(std::format(
                    "parameter \"{}\" = {}: \"{}\" = {} evaluates to {}", name,
                    value, params_[j].name, params_[j].expr, x));
            }
            check_param_(params_[j], x);
            vals[j] = x;
            moved[j] = 1;
        }
        for (const auto& bd : bindings_) {
            if (!moved[bd.param]) continue;
            const auto& spec = ir::fields_of(pool_.kind_of(bd.branch))[bd.field];
            if (branch_rate_field_(FieldRef_{bd.branch, bd.field, &spec})) continue;
            if (!ir::within(spec.bound, vals[bd.param])) {
                throw std::invalid_argument(std::format(
                    "parameter \"{}\" = {}: field {} of device \"{}\" must "
                    "be {}", params_[bd.param].name, vals[bd.param], spec.name,
                    graph_.branch_name(bd.branch), ir::bound_text(spec.bound)));
            }
        }
        // Every driven device checked on a copy first (all, or nothing).
        std::vector<std::pair<Index, pwl::DevicePool::ParamsVariant>> next;
        std::vector<std::pair<Index, Real>> next_R_on;   // branch-form devices
        for (const auto& bd : bindings_) {
            if (!moved[bd.param]) continue;
            const Real value = vals[bd.param];
            auto it = std::find_if(next.begin(), next.end(),
                [&](const auto& x) { return x.first == bd.branch; });
            if (it == next.end()) {
                next.emplace_back(bd.branch, pool_.params_of(bd.branch));
                it = std::prev(next.end());
            }
            const auto& spec = ir::fields_of(pool_.kind_of(bd.branch))[bd.field];
            if (const FieldRef_ fr{bd.branch, bd.field, &spec}; branch_rate_field_(fr)) {
                auto jt = std::find_if(next_R_on.begin(), next_R_on.end(),
                    [&](const auto& x) { return x.first == bd.branch; });
                if (jt == next_R_on.end()) {
                    next_R_on.emplace_back(bd.branch, pool_.branch_R_on(bd.branch));
                    jt = std::prev(next_R_on.end());
                }
                set_branch_rate_(params_[bd.param].name, spec.name, it->second,
                                 fr, value, jt->second);
                continue;
            }
            spec.set(it->second, value);
            try {
                ir::check_device(it->second, spec.name);
            } catch (const std::invalid_argument& e) {
                throw std::invalid_argument(std::format(
                    "parameter \"{}\" = {}: device \"{}\": {}",
                    params_[bd.param].name, value, graph_.branch_name(bd.branch),
                    e.what()));
            }
        }
        for (std::size_t j = 0; j < params_.size(); ++j) params_[j].value = vals[j];
        for (auto& [b, params] : next) {
            pool_.params_of_mut(b) = std::move(params);
            pool_.sync_derived_values(b);
        }
        for (const auto& [b, R_on] : next_R_on) pool_.set_branch_form(b, R_on);
    }

    /// Read one value field (`"R1.R"`), as `set_value` resolves it.
    [[nodiscard]] Real get_value(std::string_view device_dot_field) const {
        const auto dot = device_dot_field.rfind('.');
        const auto dev = dot == std::string_view::npos
            ? device_dot_field : device_dot_field.substr(0, dot);
        const auto hit = branch_index_.find(dev);
        const auto* spec = (hit == branch_index_.end() ||
                            dot == std::string_view::npos)
            ? nullptr
            : ir::find_field(pool_.kind_of(hit->second),
                             device_dot_field.substr(dot + 1));
        if (hit != branch_index_.end() && dot != std::string_view::npos &&
            pool_.is_branch_form(hit->second) &&
            device_dot_field.substr(dot + 1) == "R_on") {
            return pool_.branch_R_on(hit->second);
        }
        if (spec == nullptr) {
            throw std::invalid_argument(std::format(
                "get_value(\"{}\"): no such device value field",
                device_dot_field));
        }
        return spec->get(pool_.params_of(hit->second));
    }

    /// Return the node index for `name`, creating it if not
    /// yet registered. `"gnd"` / `"GND"` / `"0"` all map to
    /// `graph().ground()` without consuming a node slot.
    ///
    /// Takes a `std::string_view` so call sites using string
    /// literals (the DSL's common case) skip the per-call
    /// `std::string` allocation; the materialised owned copy
    /// only happens on the first insertion of a given name.
    Index node(std::string_view name) {
        return resolve_node_(name);
    }

    /// Look up or create node `name` and declare its domain (group 9):
    /// `node("tj", ir::Domain::Thermal)`. A node never declared is
    /// electrical unless a typed pin implies otherwise (a PMSM's speed
    /// and angle pins are mechanical). Ground is the reference of every
    /// domain and takes no tag; a second, different declaration is
    /// refused. Magnetic is the permeance domain: declaring it marks a
    /// magnetic node (as a winding or permeance pin does), which is the
    /// one record of it (YAML `magnetic_nodes`, the content hash).
    Index node(std::string_view name, ir::Domain d) {
        if (is_ground_alias_(name)) {
            throw std::invalid_argument(std::format(
                "node(\"{}\"): ground is the reference of every domain and "
                "takes no domain", name));
        }
        const Index i = resolve_node_(name);
        const auto declared = node_domains_.find(i);
        if (d == ir::Domain::Magnetic) {
            if (declared != node_domains_.end()) {
                throw std::invalid_argument(std::format(
                    "node(\"{}\"): already declared {}, now magnetic", name,
                    ir::domain_name(declared->second)));
            }
            pool_.mark_flux_node(i);
            return i;
        }
        if (pool_.is_flux_node(i)) {
            throw std::invalid_argument(std::format(
                "node(\"{}\"): already magnetic (a winding / permeance pin "
                "or a declaration), now {}", name, ir::domain_name(d)));
        }
        const auto [it, fresh] = node_domains_.emplace(i, d);
        if (!fresh && it->second != d) {
            throw std::invalid_argument(std::format(
                "node(\"{}\"): already declared {}, now {}", name,
                ir::domain_name(it->second), ir::domain_name(d)));
        }
        return i;
    }

    /// The domains declared with `node(name, domain)` (node index ->
    /// domain); nodes not listed were never declared.
    [[nodiscard]] const std::unordered_map<Index, ir::Domain>& declared_domains() const noexcept {
        return node_domains_;
    }

    // -------- Add methods --------------------------------------------------

    CircuitBuilder& add_voltage_source(
        std::string_view name, std::string_view from,
        std::string_view to, Real V) {
        const Index from_idx = resolve_node_(from);
        const Index to_idx   = resolve_node_(to);
        const Index b_id = add_branch_(
            name, from_idx, to_idx,
            topology::BranchKind::Source);
        pool_.add_voltage_source(
            b_id, models::VoltageSource::Params{V});
        return *this;
    }

    /// Add a PWM voltage source (Layer 2 V4) — a square-
    /// wave switching between `v_high` and `v_low` at the
    /// given `frequency` and `duty` cycle.
    ///
    /// Eliminates the common SMPS pattern of writing a
    /// custom `b_extra_fn(t)` lambda for PWM gate drives.
    /// `run_transient` automatically overlays the PWM
    /// value at each timestep.
    ///
    /// Parameters:
    ///   v_high     [V]  output during ON portion
    ///   v_low      [V]  output during OFF portion
    ///   frequency  [Hz] switching frequency
    ///   duty       [-]  ON-time fraction ∈ [0, 1]
    ///   phase      [s]  start-of-cycle offset (default 0)
    CircuitBuilder& add_pwm_voltage_source(
        std::string_view name, std::string_view from,
        std::string_view to, Real v_high, Real v_low,
        Real frequency, Real duty,
        Real phase = Real{0}) {
        const Index from_idx = resolve_node_(from);
        const Index to_idx   = resolve_node_(to);
        const Index b_id = add_branch_(
            name, from_idx, to_idx,
            topology::BranchKind::Source);
        pool_.add_pwm_voltage_source(
            b_id, models::PWMVoltageSource::Params{
                .v_high     = v_high,
                .v_low      = v_low,
                .frequency  = frequency,
                .duty       = duty,
                .phase      = phase,
            });
        return *this;
    }

    /// Add a sinusoidal AC voltage source (Layer 2 V11).
    ///   v_dc         [V]   DC offset
    ///   v_amplitude  [V]   peak amplitude of sine wave
    ///   frequency    [Hz]  fundamental frequency
    ///   phase        [rad] phase angle (default 0)
    /// Output: v(t) = v_dc + v_amplitude · sin(2π·f·t + φ).
    CircuitBuilder& add_sine_voltage_source(
        std::string_view name, std::string_view from,
        std::string_view to,
        Real v_dc, Real v_amplitude,
        Real frequency, Real phase = Real{0}) {
        const Index from_idx = resolve_node_(from);
        const Index to_idx   = resolve_node_(to);
        const Index b_id = add_branch_(
            name, from_idx, to_idx,
            topology::BranchKind::Source);
        pool_.add_sine_voltage_source(
            b_id, models::SineVoltageSource::Params{
                .v_dc        = v_dc,
                .v_amplitude = v_amplitude,
                .frequency   = frequency,
                .phase       = phase,
            });
        return *this;
    }

    /// Add a 3-terminal SH1 MOSFET (Layer 2 V13). The drain-
    /// source path is a `BranchKind::Nonlinear` branch; the
    /// gate is just a node reference (no current flow on
    /// Level 1 — ideal gate). Newton stamps both the drain-
    /// source and drain-gate Jacobian off-diagonals.
    ///
    ///   K           [A/V²] transconductance parameter
    ///   V_T         [V]    threshold voltage
    ///   lambda      [1/V]  channel-length modulation
    ///   kappa       [1/V]  cutoff-region sigmoid sharpness
    CircuitBuilder& add_mosfet_level1(
        std::string_view name,
        std::string_view drain, std::string_view source,
        std::string_view gate,
        Real K, Real V_T,
        Real lambda = Real{0.02},
        Real kappa  = Real{15.0},
        bool with_body_diode = true,
        Real V_F = Real{0.7},
        std::string_view form = "conductance") {
        const bool branch = is_branch_form_("add_mosfet_level1", name, form);
        require_form_target_("add_mosfet_level1", name, branch, with_body_diode,
                             "with_body_diode");
        if (with_body_diode) require_diode_drop_("add_mosfet_level1", name, V_F);
        const Index drain_idx  = resolve_node_(drain);
        const Index source_idx = resolve_node_(source);
        const Index gate_idx   = resolve_node_(gate);
        const Index b_id = add_branch_(
            name, drain_idx, source_idx,
            topology::BranchKind::Nonlinear);
        pool_.add_mosfet_level1(
            b_id, gate_idx,
            models::MosfetLevel1::Params{
                .K = K, .V_T = V_T,
                .lambda = lambda, .kappa = kappa,
            });
        // The intrinsic anti-parallel body diode, ON BY DEFAULT
        // (v2.0, audit C.1) — see `add_mosfet` for why. It is no
        // longer a numerical crutch: since the third quadrant was
        // symmetrized there is no spurious V_DS < 0 root for
        // Newton to fall into. It is here because it is part of
        // the device, and because it is what carries the current
        // when the GATE IS OFF, where the channel correctly
        // blocks and an inductive load would otherwise have no
        // path at all. Pass `with_body_diode = false` for an
        // eGaN HEMT, which has no p-n body diode. `V_F` is the
        // diode's conduction DROP (v = V_F + i/g_on while on, PSIM
        // style); it also turns on at V_F.
        if (with_body_diode) {
            const std::string body_name = std::string{name} + "_body";
            const Index body_b = add_branch_(
                body_name, source_idx, drain_idx,
                topology::BranchKind::Switch);
            pool_.add_diode(body_b,
                /*g_on=*/Real{1e3},
                /*g_off=*/Real{1e-9},
                /*V_th=*/Real{0}, /*V_f=*/V_F);
            if (branch) pool_.set_branch_form(body_b, Real{1} / Real{1e3});
        }
        return *this;
    }

    /// Add a 4-terminal VCVS (Layer 2 V15):
    ///   V(out_pos) − V(out_neg) = gain · (V(in_pos) − V(in_neg))
    /// Use a high gain (e.g. 1e5) plus negative feedback for
    /// an ideal-op-amp approximation.
    CircuitBuilder& add_vcvs(
        std::string_view name,
        std::string_view in_pos,  std::string_view in_neg,
        std::string_view out_pos, std::string_view out_neg,
        Real gain) {
        const Index inp_idx = resolve_node_(in_pos);
        const Index inn_idx = resolve_node_(in_neg);
        const Index outp_idx = resolve_node_(out_pos);
        const Index outn_idx = resolve_node_(out_neg);
        const Index b_id = add_branch_(
            name, outp_idx, outn_idx,
            topology::BranchKind::Source);
        pool_.add_vcvs(
            b_id, inp_idx, inn_idx,
            models::VCVS::Params{.gain = gain});
        return *this;
    }

    // ---- add-controlled-source-set --------------------------------------
    //
    // Linear controlled sources and waveform current sources
    // (models/controlled_sources.hpp). A current output follows
    // `add_current_source`: a positive value leaves at `n_pos` into the
    // external circuit and returns at `n_neg`.

    /// VCCS: i = gm·(V(in_pos) − V(in_neg)) out of `n_pos` [S].
    CircuitBuilder& add_vccs(std::string_view name, std::string_view in_pos,
                             std::string_view in_neg, std::string_view n_pos,
                             std::string_view n_neg, Real gm) {
        require_finite_("add_vccs", name, "gm", gm);
        const Index cp = resolve_node_(in_pos);
        const Index cn = resolve_node_(in_neg);
        // Sequenced: function arguments have no evaluation order, so GCC
        // and MSVC numbered two new nodes the other way round from Clang.
        const Index from = resolve_node_(n_pos);
        const Index to = resolve_node_(n_neg);
        const Index b_id = add_branch_(name, from, to,
                                       topology::BranchKind::Source);
        pool_.add_vccs(b_id, cp, cn, models::VCCS::Params{.gm = gm});
        return *this;
    }

    /// CCVS: V(out_pos) − V(out_neg) = rm·i(control) [Ω]; `control` names
    /// a branch with a current unknown, added before this one.
    CircuitBuilder& add_ccvs(std::string_view name, std::string_view control,
                             std::string_view out_pos,
                             std::string_view out_neg, Real rm) {
        require_finite_("add_ccvs", name, "rm", rm);
        const Index c = sensed_branch_("add_ccvs", name, control);
        // Sequenced: function arguments have no evaluation order, so GCC
        // and MSVC numbered two new nodes the other way round from Clang.
        const Index from = resolve_node_(out_pos);
        const Index to = resolve_node_(out_neg);
        const Index b_id = add_branch_(name, from, to,
                                       topology::BranchKind::Source);
        pool_.add_ccvs(b_id, c, models::CCVS::Params{.rm = rm});
        return *this;
    }

    /// CCCS: i = gain·i(control) out of `n_pos`.
    CircuitBuilder& add_cccs(std::string_view name, std::string_view control,
                             std::string_view n_pos, std::string_view n_neg,
                             Real gain) {
        require_finite_("add_cccs", name, "gain", gain);
        const Index c = sensed_branch_("add_cccs", name, control);
        // Sequenced: function arguments have no evaluation order, so GCC
        // and MSVC numbered two new nodes the other way round from Clang.
        const Index from = resolve_node_(n_pos);
        const Index to = resolve_node_(n_neg);
        const Index b_id = add_branch_(name, from, to,
                                       topology::BranchKind::Source);
        pool_.add_cccs(b_id, c, models::CCCS::Params{.gain = gain});
        return *this;
    }

    /// Gyrator: i_1 = g·v_2, i_2 = −g·v_1 [S], currents INTO p1_pos and
    /// p2_pos. Lossless; Z at one port appears as 1/(g²·Z) at the other.
    /// `res.i(name)` is i_2 (port 2 is the branch).
    CircuitBuilder& add_gyrator(std::string_view name, std::string_view p1_pos,
                                std::string_view p1_neg,
                                std::string_view p2_pos,
                                std::string_view p2_neg, Real g) {
        require_finite_("add_gyrator", name, "g", g);
        const Index a = resolve_node_(p1_pos);
        const Index c = resolve_node_(p1_neg);
        // Sequenced: function arguments have no evaluation order, so GCC
        // and MSVC numbered two new nodes the other way round from Clang.
        const Index from = resolve_node_(p2_pos);
        const Index to = resolve_node_(p2_neg);
        const Index b_id = add_branch_(name, from, to,
                                       topology::BranchKind::Source);
        pool_.add_gyrator(b_id, a, c, models::Gyrator::Params{.g = g});
        return *this;
    }

    // ---- add-permeance-magnetic-domain ---------------------------------
    // A magnetic network in the gyrator–capacitor form: a magnetic node's
    // potential is the magnetomotive force F [A], the through variable is
    // the flux rate dΦ/dt [V], F·dΦ/dt is power. A permeance P [H] is a
    // capacitor (Φ = P·F), a magnetic resistance is a resistor
    // (F = R_m·dΦ/dt, loss R_m·(dΦ/dt)²), a winding is a gyrator. Every
    // magnetic island needs one node tied to ground (the shared
    // reference); preflight refuses an island without one instead of
    // inserting a tie resistor, which would be a spurious magnetic loss.

    /// Winding of `turns` turns: electrical port (e_pos, e_neg), magnetic
    /// port (m_pos, m_neg). v_e = N·dΦ/dt and F(m_pos) − F(m_neg) = N·i_e,
    /// with i_e INTO e_pos and the flux rate dΦ/dt leaving m_pos into the
    /// magnetic network. The gyrator of `add_gyrator` with g = 1/N, so
    /// lossless: v_e·i_e = F·dΦ/dt. `res.i(name, port=1)` is i_e.
    CircuitBuilder& add_winding(std::string_view name, std::string_view e_pos,
                                std::string_view e_neg, std::string_view m_pos,
                                std::string_view m_neg, Real turns) {
        if (!(turns > Real{0}) || !std::isfinite(turns)) {
            throw std::invalid_argument(std::format(
                "add_winding(\"{}\"): turns must be positive and finite (got {}); "
                "swap m_pos and m_neg to reverse the winding.", name, turns));
        }
        add_gyrator(name, e_pos, e_neg, m_pos, m_neg, Real{1} / turns);
        mark_flux_(m_pos);
        mark_flux_(m_neg);
        return *this;
    }

    /// Linear permeance P [H] between magnetic nodes: Φ = P·F, stored
    /// energy P·F²/2. A capacitor of value P.
    CircuitBuilder& add_permeance(std::string_view name, std::string_view m_a,
                                  std::string_view m_b, Real P) {
        if (!(P > Real{0}) || !std::isfinite(P)) {
            throw std::invalid_argument(std::format(
                "add_permeance(\"{}\"): P must be positive and finite (got {}).",
                name, P));
        }
        add_capacitor(name, m_a, m_b, P);
        mark_flux_(m_a);
        mark_flux_(m_b);
        return *this;
    }

    /// Air gap of cross-section `area` [m²] and length `length` [m]:
    /// P = μ₀·area/length (no fringing).
    CircuitBuilder& add_air_gap(std::string_view name, std::string_view m_a,
                                std::string_view m_b, Real area, Real length) {
        require_geometry_("add_air_gap", name, area, length);
        add_permeance(name, m_a, m_b, models::MU_0 * area / length);
        pool_.set_magnetic_geometry(graph_.num_branches() - 1, area, length);
        return *this;
    }

    /// Magnetic resistance R_m [S = A/V]: F = R_m·dΦ/dt, loss
    /// R_m·(dΦ/dt)², classical eddy loss of a core segment (a lamination
    /// of conductivity σ, thickness d, length l, area A: R_m = σ·d²·l/(12·A)).
    /// In series with a winding's flux path it appears on the electrical
    /// side as a resistance N²/R_m across the winding.
    CircuitBuilder& add_magnetic_resistance(std::string_view name,
                                            std::string_view m_a,
                                            std::string_view m_b, Real R_m) {
        if (!(R_m > Real{0}) || !std::isfinite(R_m)) {
            throw std::invalid_argument(std::format(
                "add_magnetic_resistance(\"{}\"): R_m must be positive and finite "
                "(got {}).", name, R_m));
        }
        add_resistor(name, m_a, m_b, R_m);
        mark_flux_(m_a);
        mark_flux_(m_b);
        return *this;
    }

    /// Saturable core segment of area `area` [m²] and length `length` [m]
    /// with the `GappedCore` material law B = μ₀·(H + M_s·tanh(H/H₀)),
    /// M_s = B_sat/μ₀, H₀ = M_s/(μ_r − 1), H = F/length:
    ///     Φ(F) = μ₀·A·[F/l + M_s·tanh(F/(l·H₀))]
    ///     P(F) = (μ₀·A/l)·[1 + (μ_r − 1)·sech²(F/(l·H₀))]
    /// stamped in flux (charge) form, so flux is conserved. A gap is a
    /// separate `add_air_gap` in series. Newton engines only (pwl,
    /// trbdf2); the event-driven engines refuse it by name.
    CircuitBuilder& add_saturable_permeance(std::string_view name,
                                            std::string_view m_a,
                                            std::string_view m_b, Real area,
                                            Real length, Real mu_r, Real B_sat) {
        require_geometry_("add_saturable_permeance", name, area, length);
        if (!(mu_r > Real{1}) || !std::isfinite(mu_r)) {
            throw std::invalid_argument(std::format(
                "add_saturable_permeance(\"{}\"): mu_r must be > 1 and finite "
                "(got {}).", name, mu_r));
        }
        if (!(B_sat > Real{0}) || !std::isfinite(B_sat)) {
            throw std::invalid_argument(std::format(
                "add_saturable_permeance(\"{}\"): B_sat must be positive and "
                "finite (got {}).", name, B_sat));
        }
        const Real p_air = models::MU_0 * area / length;
        const Real h0 = (B_sat / models::MU_0) / (mu_r - Real{1});
        return add_permeance_law(
            name, m_a, m_b,
            models::NonlinearCapacitor::tanh_law(mu_r * p_air, p_air, length * h0),
            area, length);
    }

    /// Nonlinear permeance with an explicit charge law Φ(F) (a `tanh` law
    /// or a `ChargeTable` with knots (F, Φ, P)); `area`, `length` > 0 give
    /// the B and H outputs, 0 leaves them undefined.
    CircuitBuilder& add_permeance_law(std::string_view name, std::string_view m_a,
                                      std::string_view m_b,
                                      const models::NonlinearCapacitor::Params& law,
                                      Real area = Real{0}, Real length = Real{0}) {
        if (law.law == models::ChargeLawKind::Junction ||
            law.law == models::ChargeLawKind::VdmosCgd) {
            throw std::invalid_argument(std::format(
                "add_permeance_law(\"{}\"): a permeance needs an odd law "
                "(tanh or a table), not {}.", name,
                models::NonlinearCapacitor::law_name(law)));
        }
        if (area != Real{0} || length != Real{0}) {
            require_geometry_("add_permeance_law", name, area, length);
        }
        add_nonlinear_capacitor_law(name, m_a, m_b, law);
        if (area > Real{0}) {
            pool_.set_magnetic_geometry(graph_.num_branches() - 1, area, length);
        }
        mark_flux_(m_a);
        mark_flux_(m_b);
        return *this;
    }

    /// i(t) = i_dc + i_amplitude·sin(2π·frequency·t + phase) out of
    /// `n_pos`; `phase` in radians.
    CircuitBuilder& add_sine_current_source(
        std::string_view name, std::string_view n_pos,
        std::string_view n_neg, Real i_dc, Real i_amplitude, Real frequency,
        Real phase = Real{0}) {
        for (const auto& [k, v] : {std::pair{"i_dc", i_dc},
                                   std::pair{"i_amplitude", i_amplitude},
                                   std::pair{"frequency", frequency},
                                   std::pair{"phase", phase}}) {
            require_finite_("add_sine_current_source", name, k, v);
        }
        // Sequenced: function arguments have no evaluation order, so GCC
        // and MSVC numbered two new nodes the other way round from Clang.
        const Index from = resolve_node_(n_pos);
        const Index to = resolve_node_(n_neg);
        const Index b_id = add_branch_(name, from, to,
                                       topology::BranchKind::Source);
        pool_.add_sine_current_source(
            b_id, models::SineCurrentSource::Params{
                      {.v_dc = i_dc, .v_amplitude = i_amplitude,
                       .frequency = frequency, .phase = phase}});
        return *this;
    }

    /// The trapezoid of `add_pulse_voltage_source` as a current out of
    /// `n_pos` (same parameters and edge rules).
    CircuitBuilder& add_pulse_current_source(
        std::string_view name, std::string_view n_pos,
        std::string_view n_neg, Real i_initial, Real i_pulsed, Real t_start,
        Real pulse_width, Real period = Real{0}, Real rise_time = Real{0},
        Real fall_time = Real{0}) {
        for (const auto& [k, v] :
             {std::pair{"i_initial", i_initial}, std::pair{"i_pulsed", i_pulsed},
              std::pair{"t_start", t_start}, std::pair{"pulse_width", pulse_width},
              std::pair{"period", period}, std::pair{"rise_time", rise_time},
              std::pair{"fall_time", fall_time}}) {
            require_finite_("add_pulse_current_source", name, k, v);
        }
        // Sequenced: function arguments have no evaluation order, so GCC
        // and MSVC numbered two new nodes the other way round from Clang.
        const Index from = resolve_node_(n_pos);
        const Index to = resolve_node_(n_neg);
        const Index b_id = add_branch_(name, from, to,
                                       topology::BranchKind::Source);
        pool_.add_pulse_current_source(
            b_id, models::PulseCurrentSource::Params{
                      {.v_initial = i_initial, .v_pulsed = i_pulsed,
                       .t_start = t_start, .pulse_width = pulse_width,
                       .period = period, .rise_time = rise_time,
                       .fall_time = fall_time}});
        return *this;
    }

    /// Piecewise-linear table current out of `n_pos`: linear between the
    /// knots (t[k], i[k]), i[0] before t[0], then i[last] — or the table
    /// repeated with period t[last] − t[0] when `periodic`.
    CircuitBuilder& add_pwl_current_source(
        std::string_view name, std::string_view n_pos,
        std::string_view n_neg, std::vector<Real> t, std::vector<Real> i,
        bool periodic = false) {
        models::PwlWaveform w{std::move(t), std::move(i), periodic};
        models::PwlWaveform::validate(
            w, std::format("add_pwl_current_source(\"{}\")", name));
        // Sequenced: function arguments have no evaluation order, so GCC
        // and MSVC numbered two new nodes the other way round from Clang.
        const Index from = resolve_node_(n_pos);
        const Index to = resolve_node_(n_neg);
        const Index b_id = add_branch_(name, from, to,
                                       topology::BranchKind::Source);
        pool_.add_pwl_current_source(
            b_id, models::PwlCurrentSource::Params{std::move(w)});
        return *this;
    }

    /// Phase 4 C.4 — IDEAL TRANSFORMER: v_s = n·v_p, i_p = −n·i_s,
    /// n = N_s/N_p. The one magnetics element the kernel lacked.
    /// The secondary is the branch (its current is `i(name)`); the
    /// primary is a pair of node references. It transforms DC — put
    /// a magnetising inductance across the primary if the physical
    /// device has one (the saturable transformer does that for you).
    CircuitBuilder& add_ideal_transformer(
        std::string_view name,
        std::string_view p_from, std::string_view p_to,
        std::string_view s_from, std::string_view s_to,
        Real n) {
        if (!(n > Real{0}) || !std::isfinite(n)) {
            throw std::invalid_argument(std::format(
                "add_ideal_transformer(\"{}\"): turns ratio n = N_s/N_p "
                "must be a positive finite number (got {}). Reverse the "
                "secondary terminals for a polarity flip rather than "
                "passing a negative ratio.", name, n));
        }
        const Index pf = resolve_node_(p_from);
        const Index pt = resolve_node_(p_to);
        const Index sf = resolve_node_(s_from);
        const Index st = resolve_node_(s_to);
        if (pf == pt) {
            throw std::invalid_argument(std::format(
                "add_ideal_transformer(\"{}\"): primary terminals are the "
                "same node '{}' — the primary would see zero voltage and "
                "the secondary would be pinned to zero.", name, p_from));
        }
        if (sf == st) {
            throw std::invalid_argument(std::format(
                "add_ideal_transformer(\"{}\"): secondary terminals are "
                "the same node '{}'.", name, s_from));
        }
        const Index b_id = add_branch_(
            name, sf, st, topology::BranchKind::Source);
        pool_.add_ideal_transformer(
            b_id, pf, pt, models::IdealTransformer::Params{.n = n});
        return *this;
    }

    /// add-realistic-passives section 5 (D18): a two-conductor Bergeron
    /// line of surge impedance `Z0` [Ω] and one-way `delay` [s] between
    /// port a (`a`, `a_ref`) and port b (`b`, `b_ref`). Lossless (`R` = 0):
    /// one device, branches `name` (port a) and `name.b` (port b), each
    /// carrying the current INTO the line at its port. `R` > 0 [Ω, total
    /// series]: R/4 (`name.ra`), a lossless half (`name`, `name.h1.b`),
    /// R/2 (`name.rm`), the other half (`name.h2`, `name.b`), R/4
    /// (`name.rb`); the halves' middle reference is `a_ref`. Valid for
    /// R ≪ Z0: R > Z0 is refused (use the π model). A wire at DC.
    CircuitBuilder& add_transmission_line(
        std::string_view name, std::string_view a, std::string_view a_ref,
        std::string_view b, std::string_view b_ref, Real Z0, Real delay,
        Real R = Real{0}) {
        const auto who = std::format("add_transmission_line(\"{}\")", name);
        if (name.empty()) {
            throw std::invalid_argument("add_transmission_line: the line needs a name");
        }
        if (!(Z0 > Real{0}) || !std::isfinite(Z0)) {
            throw std::invalid_argument(std::format(
                "{}: Z0 must be finite and > 0 (got {}).", who, Z0));
        }
        if (!(delay > Real{0}) || !std::isfinite(delay)) {
            throw std::invalid_argument(std::format(
                "{}: delay must be finite and > 0 (got {}).", who, delay));
        }
        if (!(R >= Real{0}) || !std::isfinite(R)) {
            throw std::invalid_argument(std::format(
                "{}: R must be finite and >= 0 (got {}).", who, R));
        }
        if (R > Z0) {
            throw std::invalid_argument(std::format(
                "{}: R = {} ohm exceeds Z0 = {} ohm; the lumped R/4-R/2-R/4 "
                "losses are valid for R << Z0 only. Use model='pi' with "
                "sections for a resistive line.", who, R, Z0));
        }
        // sequenced: resolve_node_ creates nodes (no two in one expression)
        const Index ia = resolve_node_(a);
        const Index iar = resolve_node_(a_ref);
        const Index ib = resolve_node_(b);
        const Index ibr = resolve_node_(b_ref);
        if (ia == iar || ib == ibr) {
            throw std::invalid_argument(std::format(
                "{}: a port's two terminals are the same node.", who));
        }
        const std::string nm{name};
        auto line = [&](const std::string& na, const std::string& nb,
                        std::string_view pa, std::string_view pr,
                        std::string_view qa, std::string_view qr, Real tau) {
            const Index n0 = resolve_node_(pa);
            const Index n1 = resolve_node_(pr);
            const Index n2 = resolve_node_(qa);
            const Index n3 = resolve_node_(qr);
            const Index ba = add_branch_(na, n0, n1, topology::BranchKind::Source);
            const Index bb = add_branch_(nb, n2, n3, topology::BranchKind::Source);
            pool_.add_transmission_line(
                ba, bb, models::TransmissionLine::Params{.Z0 = Z0, .delay = tau});
        };
        if (R == Real{0}) {
            line(nm, nm + ".b", a, a_ref, b, b_ref, delay);
            return *this;
        }
        const std::string na = nm + ".na", m1 = nm + ".m1", m2 = nm + ".m2",
                          nb = nm + ".nb";
        add_resistor(nm + ".ra", a, na, R / Real{4});
        line(nm, nm + ".h1.b", na, a_ref, m1, a_ref, delay / Real{2});
        add_resistor(nm + ".rm", m1, m2, R / Real{2});
        line(nm + ".h2", nm + ".b", m2, a_ref, nb, b_ref, delay / Real{2});
        add_resistor(nm + ".rb", nb, b, R / Real{4});
        return *this;
    }

    /// Phase 4 C.4 — a saturable inductor whose law is a TABLE:
    /// (i_k, λ_k) knots for i ≥ 0 from the origin, strictly increasing
    /// in both, extended as an odd function. Monotone-cubic between
    /// knots (L > 0 everywhere), linear beyond the last one. The
    /// device is a `SaturableInductor` in every other respect —
    /// same history, same TR-BDF2 stage, same result accessors.
    CircuitBuilder& add_saturable_inductor_table(
        std::string_view name,
        std::string_view n_pos, std::string_view n_neg,
        std::vector<Real> i_knots, std::vector<Real> lambda_knots) {
        auto table = std::make_shared<const models::FluxTable>(
            std::move(i_knots), std::move(lambda_knots),
            std::format("add_saturable_inductor_table(\"{}\")", name));
        models::SaturableInductor::Params p;
        p.L_0 = table->L_0();
        p.L_residual = table->L_residual();
        p.I_sat = table->i_max();
        p.table = std::move(table);
        return add_saturable_inductor_params_(name, n_pos, n_neg, p);
    }

    /// Phase 4 C.4 — a saturable inductor on a GAPPED CORE, from
    /// geometry: N turns, effective area Ae [m²], mean path le [m],
    /// total gap lg [m], initial μ_r, and B_sat [T] (≡ μ₀·M_s, the
    /// datasheet value). The λ(i) table is generated by sweeping the
    /// core field H through B = μ₀(H + M_s·tanh(H/H₀)) and Ampère's
    /// law, with the exact slope at every knot —
    /// see models/gapped_core.hpp for the derivation and the worked
    /// ETD29 numbers. This is the magnetising branch the saturable
    /// transformer is built on.
    CircuitBuilder& add_gapped_core_inductor(
        std::string_view name,
        std::string_view n_pos, std::string_view n_neg,
        Real N, Real Ae, Real le, Real lg,
        Real mu_r0 = Real{2000}, Real B_sat = Real{0.35},
        Size knots = 128) {
        models::GappedCore::Params c;
        c.N = N; c.Ae = Ae; c.le = le; c.lg = lg;
        c.mu_r0 = mu_r0; c.B_sat = B_sat; c.knots = knots;
        auto table = std::make_shared<const models::FluxTable>(
            models::GappedCore::make_table(
                c, std::format("add_gapped_core_inductor(\"{}\")", name)));
        models::SaturableInductor::Params p;
        p.L_0 = table->L_0();
        p.L_residual = table->L_residual();
        p.I_sat = models::GappedCore::knee_current(c);
        p.table = std::move(table);
        return add_saturable_inductor_params_(name, n_pos, n_neg, p);
    }

    /// Phase 4 C.4 — HYSTERETIC CORE INDUCTOR: Jiles-Atherton INSIDE
    /// the Newton loop. N turns on a core (Ae, le, TOTAL gap lg) of a
    /// material given by its five JA parameters. The magnetisation is
    /// solved at the same time level as the current, with its exact
    /// tangent in the Jacobian; there is no dummy source, no
    /// observer, and no one-step lag.
    ///
    /// The observer it replaces (`add_hysteretic_inductor` +
    /// `make_hysteretic_inductor_observer` in Python) injected
    /// ψ·dM/dt from the PREVIOUS step with its sign inverted — the
    /// magnetisation acted as a negative inductance (current leading
    /// voltage, |I₁| > V/R on a passive branch) — and was unstable
    /// above q = L_M/(dt(R + 2L₀/dt)) ≈ 0.5 (measured: 0.4 → 0.999 A,
    /// 0.6 → 5e4 A, 2.0 → NaN), i.e. for every shipped use.
    ///
    /// `i(name)` is the winding current. The B–H trajectory can be
    /// replayed from it with the Python helpers (`compute_bh_loop`).
    CircuitBuilder& add_hysteretic_core_inductor(
        std::string_view name,
        std::string_view from, std::string_view to,
        Real N, Real Ae, Real le, Real lg,
        const models::JilesAthertonParams& ja,
        int substeps_min = 8, Real M0 = Real{0}) {
        models::JilesAthertonCore::Params c;
        c.N = N; c.Ae = Ae; c.le = le; c.lg = lg; c.ja = ja;
        c.substeps_min = substeps_min; c.M0 = M0;
        models::JilesAthertonCore::validate(
            c, std::format("add_hysteretic_core_inductor(\"{}\")", name));
        models::SaturableInductor::Params p;
        // Reported metadata: the initial (anhysteretic) inductance and
        // the air value; I_sat as the current at H = 3a on the virgin
        // curve.
        const Real chi0 = ja.Ms / (Real{3} * ja.a - ja.alpha * ja.Ms);
        p.L_0 = models::JilesAthertonCore::inductance_of(c, chi0);
        p.L_residual = models::JilesAthertonCore::inductance_of(c, Real{0});
        p.I_sat = models::JilesAthertonCore::current_of(c, Real{3} * ja.a, chi0 * Real{3} * ja.a);
        p.ja = std::make_shared<const models::JilesAthertonCore::Params>(c);
        return add_saturable_inductor_params_(name, from, to, p);
    }

    /// Hysteretic permeance (add-permeance-magnetic-domain 4.1): a core
    /// segment of `area` [m²], `length` [m] with the Jiles-Atherton law
    /// between magnetic nodes m_a, m_b. The dual of a one-turn
    /// `add_hysteretic_core_inductor`: a unit winding `{name}.w` whose
    /// electrical port is the internal node `{name}.e` (to ground) and the
    /// JA inductor `{name}` (N = 1, no gap) across it, so the MMF across
    /// the segment is the inductor's current (`res.i(name)`, H = F/length),
    /// the flux through it its flux linkage (Φ = A·B) and the flux rate the
    /// voltage of `{name}.e`. Existing kinds only: every engine treats it
    /// as a gyrator plus a JA inductor (Newton engines; the others refuse
    /// it by name).
    CircuitBuilder& add_hysteretic_permeance(
        std::string_view name, std::string_view m_a, std::string_view m_b,
        Real area, Real length, const models::JilesAthertonParams& ja,
        int substeps_min = 8, Real M0 = Real{0}) {
        require_geometry_("add_hysteretic_permeance", name, area, length);
        const std::string n{name};
        // validate before the winding is added (no half-built element)
        models::JilesAthertonCore::Params c;
        c.N = Real{1}; c.Ae = area; c.le = length; c.lg = Real{0}; c.ja = ja;
        c.substeps_min = substeps_min; c.M0 = M0;
        models::JilesAthertonCore::validate(
            c, std::format("add_hysteretic_permeance(\"{}\")", name));
        // magnetic ports swapped: the flux rate v_e enters at m_a and
        // leaves at m_b, so F(m_a) − F(m_b) is the inductor's current
        add_winding(n + ".w", n + ".e", "gnd", m_b, m_a, Real{1});
        return add_hysteretic_core_inductor(n, n + ".e", "gnd", Real{1}, area,
                                            length, Real{0}, ja, substeps_min,
                                            M0);
    }

    /// Excess (anomalous) loss of a core segment (add-permeance-magnetic-
    /// domain 4.2) between magnetic nodes m_a, m_b: the MMF drop
    /// F = c·u/(u² + ε²)^¼ for the flux rate u through it (m_a → m_b), the
    /// square-root law c·sign(u)·|u|^½ of Bertotti's k_x·|dB/dt|^1.5
    /// (c = k_x·l/√A) made smooth below |u| ≈ ε [V]. Under a sine flux
    /// rate of amplitude Û its loss is within (3/4)·(ε/Û)² of
    /// c·Û^1.5·0.55641: pick ε ≤ 1.15e-3·Û for 1e-6. Built as the
    /// hysteretic permeance is: a unit winding `{name}.w` on the internal
    /// node `{name}.e` (its voltage is u) and the excess-loss conductance
    /// `{name}` (`res.i(name)` is F) to ground. Newton engines only.
    CircuitBuilder& add_excess_loss(std::string_view name, std::string_view m_a,
                                    std::string_view m_b, Real c, Real eps) {
        const models::ExcessLoss::Params p{.c = c, .eps = eps};
        try {   // validate before the winding is added (no half-built element)
            models::ExcessLoss::validate(p);
        } catch (const std::invalid_argument& e) {
            throw std::invalid_argument(std::format(
                "add_excess_loss(\"{}\"): {}", name, e.what()));
        }
        const std::string n{name};
        if (branch_index_.contains(n)) {  // before the winding: no half-built element
            throw std::invalid_argument(std::format(
                "add_excess_loss(\"{}\"): the name is already used", name));
        }
        // ports swapped: the flux rate enters at m_a, leaves at m_b
        add_winding(n + ".w", n + ".e", "gnd", m_b, m_a, Real{1});
        const Index e_idx = resolve_node_(n + ".e");
        const Index g_idx = resolve_node_("gnd");
        const Index b_id = add_branch_(name, e_idx, g_idx,
                                       topology::BranchKind::Nonlinear);
        pool_.add_excess_loss(b_id, p);
        return *this;
    }

    /// One secondary of a saturable transformer: terminals, turns,
    /// and its own leakage inductance.
    struct SecondaryWinding {
        std::string from;
        std::string to;
        Real N;
        Real L_leak = Real{0};
    };

    /// Phase 4 C.4 — SATURABLE TRANSFORMER on a gapped core, with any
    /// number of secondaries.
    ///
    ///     p_from ──[ L_leak_p ]──┬──● IDEAL n₁ ●──[ L_leak,1 ]── s1_from
    ///                          [L_m]  ● IDEAL n₂ ●──[ L_leak,2 ]── s2_from
    ///     p_to   ────────────────┴──●     …     ●─────────────── …
    ///
    /// The T-model: per-winding LINEAR leakage inductances, one ideal
    /// transformer per secondary with n_k = N_k/N_p, all sharing the
    /// primary port, and ONE magnetising branch — a flux device λ(i)
    /// from the core's geometry referred to the primary — which is
    /// the only nonlinear element. There is no winding ceiling: an
    /// ideal N-port is N−1 constraint rows, one per secondary.
    ///
    /// Why not `add_transformer` / `add_multi_winding_transformer`:
    /// those are coupled inductors, linear by construction, with the
    /// magnetising inductance folded into the L_i and the M_ij. There
    /// is no place in them for a core, so nothing in them can
    /// saturate; pushed to 3× B_sat the example flyback still returned
    /// a tidy output voltage. This device runs away there, because the
    /// core does.
    ///
    /// Cross-check against the linear device below saturation: with
    /// one secondary this is the coupled pair with L_p = L_leak_p +
    /// L_m, M = n·L_m, L_s = n²·L_m + L_leak_s, i.e. k = M/√(L_p L_s).
    ///
    /// Branches created: `name.lp` (if L_leak_p > 0), `name.m` (the
    /// magnetising branch; `i(name.m)` is the magnetising current
    /// referred to the primary), then per secondary k (0-based):
    /// `name.s<k>` (the ideal secondary; `i(name.s<k>)` is its
    /// current) and `name.ls<k>` (if its leakage > 0). With a single
    /// secondary the ideal branch is named `name` and its leakage
    /// `name.ls`, so `add_saturable_transformer` keeps its names.
    CircuitBuilder& add_saturable_transformer_n(
        std::string_view name,
        std::string_view p_from, std::string_view p_to,
        Real N_p, Real L_leak_p,
        const std::vector<SecondaryWinding>& secondaries,
        Real Ae, Real le, Real lg,
        Real mu_r0 = Real{2000}, Real B_sat = Real{0.35}) {
        if (!(N_p > 0) || N_p != std::floor(N_p)) {
            throw std::invalid_argument(std::format(
                "add_saturable_transformer(\"{}\"): N_p must be a positive "
                "integer (got {}).", name, N_p));
        }
        if (secondaries.empty()) {
            throw std::invalid_argument(std::format(
                "add_saturable_transformer(\"{}\"): at least one secondary "
                "is needed; for a plain saturating choke use "
                "add_gapped_core_inductor.", name));
        }
        if (!(L_leak_p >= 0)) {
            throw std::invalid_argument(std::format(
                "add_saturable_transformer(\"{}\"): primary leakage must "
                "be >= 0 (got {}).", name, L_leak_p));
        }
        for (Size k = 0; k < secondaries.size(); ++k) {
            const auto& w = secondaries[k];
            if (!(w.N > 0) || w.N != std::floor(w.N)) {
                throw std::invalid_argument(std::format(
                    "add_saturable_transformer(\"{}\"): secondary {} turns "
                    "must be a positive integer (got {}); reverse the "
                    "terminals for a polarity flip.", name, k, w.N));
            }
            if (!(w.L_leak >= 0)) {
                throw std::invalid_argument(std::format(
                    "add_saturable_transformer(\"{}\"): secondary {} leakage "
                    "must be >= 0 (got {}).", name, k, w.L_leak));
            }
        }
        const bool single = secondaries.size() == 1;
        const std::string pm = std::format("{}.pm", name);
        // Primary side: leakage (optional) into the magnetising node.
        std::string core_from = std::string{p_from};
        if (L_leak_p > 0) {
            add_inductor(std::format("{}.lp", name), p_from, pm, L_leak_p);
            core_from = pm;
        }
        add_gapped_core_inductor(std::format("{}.m", name), core_from, p_to,
                                 N_p, Ae, le, lg, mu_r0, B_sat);
        // Secondaries: one ideal transformer each on the shared
        // primary port, then that winding's leakage (optional).
        for (Size k = 0; k < secondaries.size(); ++k) {
            const auto& w = secondaries[k];
            const std::string ideal_name =
                single ? std::string{name} : std::format("{}.s{}", name, k);
            const std::string leak_name =
                single ? std::format("{}.ls", name) : std::format("{}.ls{}", name, k);
            const std::string sm =
                single ? std::format("{}.sm", name) : std::format("{}.sm{}", name, k);
            std::string sec_from = w.from;
            if (w.L_leak > 0) {
                add_inductor(leak_name, sm, w.from, w.L_leak);
                sec_from = sm;
            }
            add_ideal_transformer(ideal_name, core_from, p_to, sec_from, w.to,
                                  w.N / N_p);
        }
        return *this;
    }

    /// The two-winding form of `add_saturable_transformer_n`.
    CircuitBuilder& add_saturable_transformer(
        std::string_view name,
        std::string_view p_from, std::string_view p_to,
        std::string_view s_from, std::string_view s_to,
        Real N_p, Real N_s,
        Real Ae, Real le, Real lg,
        Real mu_r0 = Real{2000}, Real B_sat = Real{0.35},
        Real L_leak_p = Real{0}, Real L_leak_s = Real{0}) {
        return add_saturable_transformer_n(
            name, p_from, p_to, N_p, L_leak_p,
            {SecondaryWinding{std::string{s_from}, std::string{s_to}, N_s, L_leak_s}},
            Ae, le, lg, mu_r0, B_sat);
    }

    /// Add an IDEAL OP-AMP: high-gain VCVS with single-ended
    /// output (out_neg = gnd). Default gain = 10⁵ (≈ open-
    /// loop typical for compensated devices). Combine with
    /// negative feedback to enforce the "virtual short"
    /// V_in_pos ≈ V_in_neg.
    CircuitBuilder& add_op_amp_ideal(
        std::string_view name,
        std::string_view in_pos, std::string_view in_neg,
        std::string_view out,
        Real gain = Real{1e5}) {
        return add_vcvs(name, in_pos, in_neg,
                          out, /*out_neg=*/"gnd", gain);
    }

    /// Add a 3-terminal IGBT Level 1 (Layer 2 V14). Same
    /// architectural pattern as `add_mosfet_level1`. The
    /// collector→emitter is a Nonlinear branch; gate is a
    /// node reference (no gate current — ideal gate).
    ///   V_CE_sat    [V] saturation voltage (knee)
    ///   R_CE_sat    [Ω] on-state slope resistance
    ///   V_T         [V] gate threshold
    ///   kappa       [1/V] cutoff sigmoid sharpness
    CircuitBuilder& add_igbt_level1(
        std::string_view name,
        std::string_view collector, std::string_view emitter,
        std::string_view gate,
        Real V_CE_sat = Real{1.5},
        Real R_CE_sat = Real{0.05},
        Real V_T      = Real{5.0},
        Real kappa    = Real{10.0},
        Real v_knee   = Real{0.01},
        bool with_fwd = false,
        Real tau_tail = Real{0},
        Real k_tail   = Real{0},
        Real V_F      = Real{0.7},
        std::string_view form = "conductance") {
        const bool branch = is_branch_form_("add_igbt_level1", name, form);
        require_form_target_("add_igbt_level1", name, branch, with_fwd, "with_fwd");
        if (with_fwd) require_diode_drop_("add_igbt_level1", name, V_F);
        if (!(R_CE_sat > Real{0})) {
            throw std::invalid_argument(std::format(
                "add_igbt_level1(\"{}\"): R_CE_sat must be > 0 (got {}); a "
                "zero/negative on-state resistance divides by zero in the "
                "IGBT current law and yields NaN.", name, R_CE_sat));
        }
        if (tau_tail < Real{0}) {
            throw std::invalid_argument(std::format(
                "add_igbt_level1(\"{}\"): tau_tail must be >= 0 (got {}); "
                "it is the turn-off tail's time constant, and 0 disables "
                "the tail.", name, tau_tail));
        }
        if (k_tail < Real{0} || k_tail >= Real{1}) {
            throw std::invalid_argument(std::format(
                "add_igbt_level1(\"{}\"): k_tail must be in [0, 1) (got "
                "{}); it is the FRACTION of on-state current that "
                "continues as tail after the channel cuts off, so 1 would "
                "mean the channel carries nothing at all.", name, k_tail));
        }
        if ((tau_tail > Real{0}) != (k_tail > Real{0})) {
            throw std::invalid_argument(std::format(
                "add_igbt_level1(\"{}\"): tau_tail and k_tail must be set "
                "together (got tau_tail={}, k_tail={}). A tail needs both "
                "how long it lasts and how big it starts; setting one "
                "alone models no tail at all, silently.",
                name, tau_tail, k_tail));
        }
        if (!(v_knee > Real{0})) {
            throw std::invalid_argument(std::format(
                "add_igbt_level1(\"{}\"): v_knee must be > 0 (got {}); it is "
                "the width of the collector knee below which the device "
                "blocks, and at zero the law has a corner where Newton's "
                "Jacobian jumps.", name, v_knee));
        }
        const Index c_idx = resolve_node_(collector);
        const Index e_idx = resolve_node_(emitter);
        const Index g_idx = resolve_node_(gate);
        const Index b_id = add_branch_(
            name, c_idx, e_idx,
            topology::BranchKind::Nonlinear);
        pool_.add_igbt_level1(
            b_id, g_idx,
            models::IgbtLevel1::Params{
                .V_CE_sat = V_CE_sat,
                .R_CE_sat = R_CE_sat,
                .V_T      = V_T,
                .kappa    = kappa,
                .v_knee   = v_knee,
                .tau_tail = tau_tail,
                .k_tail   = k_tail,
            });
        // Anti-parallel freewheeling diode, co-packaged in every
        // real IGBT module. Now that the transistor correctly
        // refuses reverse current, an inductive load has NO path
        // during freewheeling without this — the solve fails
        // rather than quietly running the current backwards
        // through the transistor, which is the trade this model
        // makes on purpose. `V_F` is its conduction drop.
        if (with_fwd) {
            const std::string fwd_name = std::string{name} + "_fwd";
            const Index fwd_b = add_branch_(
                fwd_name, e_idx, c_idx,
                topology::BranchKind::Switch);
            pool_.add_diode(fwd_b,
                /*g_on=*/Real{1e3},
                /*g_off=*/Real{1e-9},
                /*V_th=*/Real{0}, /*V_f=*/V_F);
            if (branch) pool_.set_branch_form(fwd_b, Real{1} / Real{1e3});
        }
        return *this;
    }

    /// Add an EXPONENTIAL (Shockley) diode — Phase 4, audit C.1.
    ///
    ///     i = I_S·(exp(v/(n·V_T)) − 1) + v·G_min
    ///
    /// Unlike `add_diode` (binary PWL) and the smooth-blend
    /// `IdealDiode`, this one does not fix the forward drop. A
    /// real junction's V_F rises ~60 mV per decade of current, so
    /// the same device drops 0.53 V at 1 mA and 0.77 V at 10 A —
    /// and a fixed-V_F model is wrong in OPPOSITE directions at
    /// the two ends, which no single fitted value can remove.
    ///
    ///   I_S    [A] saturation current (1e-12 typical Si)
    ///   n      [-] emission coefficient, 1 to 2
    ///   V_T    [V] thermal voltage kT/q; use
    ///              `ShockleyDiode::thermal_voltage(T)` for a
    ///              junction temperature other than ~300 K
    ///   G_min  [S] parallel conductance, keeps a reverse-biased
    ///              junction's node non-singular
    ///   BV     [V] reverse breakdown magnitude; 0 disables it
    ///
    /// There is deliberately no series-resistance parameter: put
    /// an ordinary resistor in series, which is exact. See the
    /// model header for why the inner iteration that would be
    /// needed here diverges.
    CircuitBuilder& add_shockley_diode(
        std::string_view name,
        std::string_view anode, std::string_view cathode,
        Real I_S   = Real{1e-12},
        Real n     = Real{1.0},
        Real V_T   = Real{0.025852},
        Real G_min = Real{1e-12},
        Real BV    = Real{0}) {
        const models::ShockleyDiode::Params p{
            .I_S = I_S, .n = n, .V_T = V_T,
            .G_min = G_min, .BV = BV,
        };
        try {   // add-unified-device-interface 12.1: name the device
            models::ShockleyDiode::validate(p);
        } catch (const std::invalid_argument& e) {
            throw std::invalid_argument(std::format(
                "add_shockley_diode(\"{}\"): {}", name, e.what()));
        }
        const Index a_idx = resolve_node_(anode);
        const Index c_idx = resolve_node_(cathode);
        const Index b_id = add_branch_(
            name, a_idx, c_idx,
            topology::BranchKind::Nonlinear);
        pool_.add_shockley_diode(b_id, p);
        return *this;
    }

    /// Add a Lauritzen-Mattsson diode: an exponential junction
    /// that also STORES CHARGE, so it recovers.
    ///
    /// v2.0 Phase 4, audit C.1. Every other diode here is static
    /// I-V, and a static law cannot recover, because recovery is
    /// stored charge leaving the device. On a double-pulse test
    /// (400 V, 20 A, 50 nH loop) the PWL and Shockley diodes both
    /// commutate 20 A straight to zero with a reverse peak of
    /// exactly 0.00000 A; a real fast-recovery Si part peaks
    /// 15-30 A negative, and that current flows through the
    /// turning-on switch, where it usually dominates turn-on loss.
    ///
    ///   I_S   [A] saturation current
    ///   n     [-] emission coefficient, 1 to 2
    ///   V_T   [V] thermal voltage kT/q
    ///   tau   [s] carrier lifetime — HOW LONG recovery lasts.
    ///             Fast-recovery Si: 10-100 ns. Standard
    ///             rectifier: microseconds.
    ///   T_M   [s] transit time — HOW HARD the reverse peak is.
    ///             Must stay well below `tau`.
    ///   G_min [S] parallel conductance
    ///
    /// The DC curve is unchanged: in steady state this is an
    /// ordinary Shockley junction with I_S scaled by
    /// tau/(tau + T_M). Only the dynamics are new. A Schottky
    /// stores no charge at all — use `add_shockley_diode` for
    /// one rather than driving `tau` toward zero here.
    CircuitBuilder& add_lauritzen_diode(
        std::string_view name,
        std::string_view anode, std::string_view cathode,
        Real I_S   = Real{1e-12},
        Real n     = Real{1.0},
        Real V_T   = Real{0.025852},
        Real tau   = Real{1e-7},
        Real T_M   = Real{1e-8},
        Real G_min = Real{1e-12}) {
        const models::LauritzenDiode::Params p{
            .I_S = I_S, .n = n, .V_T = V_T,
            .tau = tau, .T_M = T_M, .G_min = G_min,
        };
        try {   // add-unified-device-interface 12.1: name the device
            models::LauritzenDiode::validate(p);
        } catch (const std::invalid_argument& e) {
            throw std::invalid_argument(std::format(
                "add_lauritzen_diode(\"{}\"): {}", name, e.what()));
        }
        const Index a_idx = resolve_node_(anode);
        const Index c_idx = resolve_node_(cathode);
        const Index b_id = add_branch_(
            name, a_idx, c_idx,
            topology::BranchKind::Nonlinear);
        pool_.add_lauritzen_diode(b_id, p);
        return *this;
    }

    /// Add an MNA-native PMSM (Phase 4, audit C.3).
    ///
    /// Three stator branches `name_a/_b/_c` from the phase nodes to
    /// `neutral`, each with a branch-current unknown, stamped per
    /// Newton iteration with the FULL θ-dependent inductance matrix
    /// L(θ) = T⁻¹·diag(L_d, L_q, L_0)·T and the PM flux — so an
    /// IPM's d- and q-axis dynamics are exact (the observer-based
    /// `add_pmsm` uses one average L and gets τ_d wrong by +100 %,
    /// τ_q by −33 % on a 1/3 mH machine), and there is no one-step
    /// lag anywhere (the observer's costs −0.37 % of speed at
    /// dt = 5e-5 and −8 % at 5e-4).
    ///
    /// Mechanics are NODES: `omega_node` carries a capacitor J (so
    /// J·dω/dt is trapezoidal, in the same solve) and a resistor
    /// 1/B; `theta_node` carries a 1 F capacitor fed by ω. T_em from
    /// the co-energy of the same L(θ) — the reluctance torque
    /// appears because L(θ) is in the matrix, not by being added on.
    /// A speed-dependent load is simply another element on
    /// `omega_node`; `T_load` here is the constant part.
    ///
    ///   R_s, L_d, L_q [Ω, H]   psi_pm [Wb]   pole_pairs
    ///   J [kg·m²]   B [N·m·s/rad]   T_load [N·m]
    ///   L_0 [H] zero-sequence (0 → dq average; only conditioning)
    ///   omega0 [rad/s], theta0 [rad] initial mechanical state
    CircuitBuilder& add_pmsm_mna(
        std::string_view name,
        std::string_view phase_a, std::string_view phase_b,
        std::string_view phase_c, std::string_view neutral,
        std::string_view omega_node, std::string_view theta_node,
        Real R_s, Real L_d, Real L_q, Real psi_pm, Real pole_pairs,
        Real J, Real B = Real{0}, Real T_load = Real{0},
        Real L_0 = Real{0},
        Real omega0 = Real{0}, Real theta0 = Real{0},
        const std::vector<std::array<Real, 3>>& harmonics = {},
        std::shared_ptr<const models::FluxMapDQ> flux_map = {}) {
        if (!(J > Real{0})) {
            throw std::invalid_argument(std::format(
                "add_pmsm_mna(\"{}\"): J must be > 0 (got {}); it is the "
                "capacitor on the omega node, and a zero inertia leaves "
                "that node with no dynamic and no pivot.", name, J));
        }
        if (B < Real{0}) {
            throw std::invalid_argument(std::format(
                "add_pmsm_mna(\"{}\"): B must be >= 0 (got {}).", name, B));
        }
        models::PmsmMna::Params p{
            .R_s = R_s, .L_d = L_d, .L_q = L_q, .L_0 = L_0,
            .psi_pm = psi_pm, .pole_pairs = pole_pairs,
            .T_load = T_load,
        };
        if (!harmonics.empty()) {
            std::vector<models::PmsmMna::PmHarmonic> hs;
            for (const auto& t : harmonics) hs.push_back({t[0], t[1], t[2]});
            p.harmonics = std::make_shared<
                const std::vector<models::PmsmMna::PmHarmonic>>(std::move(hs));
        }
        p.flux_map = std::move(flux_map);
        try {
            models::PmsmMna::validate(p);
        } catch (const std::invalid_argument& e) {
            throw std::invalid_argument(std::format(
                "add_pmsm_mna(\"{}\"): {}", name, e.what()));
        }
        if (p.flux_map) {
            // L_d, L_q, psi_pm must be the map's origin values: they set
            // L_0's default and are what the pool reports.
            const auto o = p.flux_map->eval(Real{0}, Real{0});
            auto off = [](Real a, Real b) {
                return std::abs(a - b) > Real{1e-9} * std::max(std::abs(b), Real{1e-12});
            };
            if (off(L_d, o.hdd) || off(L_q, o.hqq) || off(psi_pm, o.gd)) {
                throw std::invalid_argument(std::format(
                    "add_pmsm_mna(\"{}\"): with a flux map, L_d, L_q and "
                    "psi_pm must equal the map's values at i = 0 ({}, {}, {}); "
                    "got ({}, {}, {})", name, o.hdd, o.hqq, o.gd, L_d, L_q, psi_pm));
            }
        }
        const Index n_idx = resolve_node_(neutral);
        const std::array<std::string_view, 3> ph{phase_a, phase_b,
                                                 phase_c};
        std::array<Index, 3> ids{};
        for (Size k = 0; k < 3; ++k) {
            const std::string bname =
                std::string{name} + "_" + "abc"[k];
            ids[k] = add_branch_(bname, resolve_node_(ph[k]), n_idx,
                                 topology::BranchKind::Nonlinear);
        }
        const Index om_idx = resolve_node_(omega_node);
        const Index th_idx = resolve_node_(theta_node);
        pool_.add_pmsm_mna(ids, om_idx, th_idx, p, omega0, theta0);
        // Mechanical circuit: ordinary linear elements, so the
        // mechanics inherit the trapezoidal companion.
        add_capacitor(std::string{name} + "_J", omega_node, "gnd", J,
                      omega0);
        if (B > Real{0}) {
            add_resistor(std::string{name} + "_B", omega_node, "gnd",
                         Real{1} / B);
        }
        add_capacitor(std::string{name} + "_theta", theta_node, "gnd",
                      Real{1}, theta0);
        return *this;
    }

    /// Add an MNA-native squirrel-cage induction machine
    /// (add-mna-native-machines group 2; `models/induction_machine_mna.hpp`).
    ///
    /// Three stator branches `name_a/_b/_c` from the phase nodes to
    /// `neutral` (branch-current unknowns, constant stator inductance
    /// in the stationary frame), two internal nodes `name_psi_ra`,
    /// `name_psi_rb` whose voltages ARE the rotor flux linkage λ_rα,
    /// λ_rβ [Wb] (1 F capacitors `name_Cra`, `name_Crb`), and the
    /// torque into `omega_node` (mechanical speed [rad/s], capacitor J
    /// `name_J`, resistor 1/B `name_B`). Rotor quantities referred to
    /// the stator; amplitude-invariant Clarke.
    ///
    ///   R_s, L_ls, R_r, L_lr, L_m [Ω, H]   pole_pairs
    ///   J [kg·m²]   B [N·m·s/rad]   T_load [N·m]   omega0 [rad/s]
    CircuitBuilder& add_induction_machine_mna(
        std::string_view name,
        std::string_view phase_a, std::string_view phase_b,
        std::string_view phase_c, std::string_view neutral,
        std::string_view omega_node,
        Real R_s, Real L_ls, Real R_r, Real L_lr, Real L_m,
        Real pole_pairs, Real J, Real B = Real{0}, Real T_load = Real{0},
        Real omega0 = Real{0}) {
        if (!(J > Real{0})) {
            throw std::invalid_argument(std::format(
                "add_induction_machine_mna(\"{}\"): J must be > 0 (got {}); "
                "it is the capacitor on the omega node.", name, J));
        }
        if (!(B >= Real{0})) {
            throw std::invalid_argument(std::format(
                "add_induction_machine_mna(\"{}\"): B must be >= 0 (got {}).",
                name, B));
        }
        const models::InductionMachineMna::Params p{
            .R_s = R_s, .L_ls = L_ls, .R_r = R_r, .L_lr = L_lr,
            .L_m = L_m, .pole_pairs = pole_pairs, .T_load = T_load,
        };
        try {
            models::InductionMachineMna::validate(p);
        } catch (const std::invalid_argument& e) {
            throw std::invalid_argument(std::format(
                "add_induction_machine_mna(\"{}\"): {}", name, e.what()));
        }
        const Index n_idx = resolve_node_(neutral);
        const std::array<std::string_view, 3> ph{phase_a, phase_b,
                                                 phase_c};
        std::array<Index, 3> ids{};
        for (Size k = 0; k < 3; ++k) {
            const std::string bname =
                std::string{name} + "_" + "abc"[k];
            ids[k] = add_branch_(bname, resolve_node_(ph[k]), n_idx,
                                 topology::BranchKind::Nonlinear);
        }
        const std::string ra = std::string{name} + "_psi_ra";
        const std::string rb = std::string{name} + "_psi_rb";
        const Index om_idx = resolve_node_(omega_node);
        const std::array<Index, 2> rn{resolve_node_(ra), resolve_node_(rb)};
        pool_.add_induction_machine_mna(ids, om_idx, rn, p, omega0);
        add_capacitor(std::string{name} + "_Cra", ra, "gnd", Real{1});
        add_capacitor(std::string{name} + "_Crb", rb, "gnd", Real{1});
        add_capacitor(std::string{name} + "_J", omega_node, "gnd", J,
                      omega0);
        if (B > Real{0}) {
            add_resistor(std::string{name} + "_B", omega_node, "gnd",
                         Real{1} / B);
        }
        return *this;
    }

    /// Add a pulse / step voltage source (Layer 2 V12).
    ///   v_initial    [V] baseline (before & between pulses)
    ///   v_pulsed     [V] level during the pulse window
    ///   t_start      [s] delay before first pulse fires
    ///   pulse_width  [s] duration of each pulse
    ///   period       [s] repetition period; 0 → single-shot
    CircuitBuilder& add_pulse_voltage_source(
        std::string_view name, std::string_view from,
        std::string_view to,
        Real v_initial, Real v_pulsed,
        Real t_start, Real pulse_width,
        Real period    = Real{0},
        Real rise_time = Real{0},
        Real fall_time = Real{0}) {
        const Index from_idx = resolve_node_(from);
        const Index to_idx   = resolve_node_(to);
        const Index b_id = add_branch_(
            name, from_idx, to_idx,
            topology::BranchKind::Source);
        pool_.add_pulse_voltage_source(
            b_id, models::PulseVoltageSource::Params{
                .v_initial   = v_initial,
                .v_pulsed    = v_pulsed,
                .t_start     = t_start,
                .pulse_width = pulse_width,
                .period      = period,
                .rise_time   = rise_time,
                .fall_time   = fall_time,
            });
        return *this;
    }

    /// Add a constant DC current source (Layer 2 V3).
    /// Positive `I` (amperes) leaves the source at `from` and
    /// returns at `to`: `add_current_source("I", "a", "gnd", 1)`
    /// into 1 Ohm gives v(a) = +1 V. (SPICE `I a 0` is the reverse.)
    ///
    /// Unlike voltage sources, current sources do NOT add a
    /// branch-current unknown to the state vector — the
    /// current is fixed at I. Useful for bias currents,
    /// photovoltaic models, dq-frame stator excitation,
    /// Norton equivalents, etc.
    ///
    /// For TIME-VARYING current (e.g. sinusoidal injection),
    /// use this with `I = 0` baseline and modulate via
    /// `b_extra_fn(t)` — same pattern as time-varying
    /// VoltageSource.
    CircuitBuilder& add_current_source(
        std::string_view name, std::string_view from,
        std::string_view to, Real I) {
        const Index from_idx = resolve_node_(from);
        const Index to_idx   = resolve_node_(to);
        const Index b_id = add_branch_(
            name, from_idx, to_idx,
            topology::BranchKind::Source);
        pool_.add_current_source(
            b_id, models::CurrentSource::Params{I});
        return *this;
    }

    CircuitBuilder& add_resistor(
        std::string_view name, std::string_view from,
        std::string_view to, Real R_ohms) {
        const Index from_idx = resolve_node_(from);
        const Index to_idx   = resolve_node_(to);
        const Index b_id = add_branch_(
            name, from_idx, to_idx,
            topology::BranchKind::PassiveLinear);
        pool_.add_resistor(
            b_id, models::Resistor::Params{
                .G = Real{1} / R_ohms});
        return *this;
    }

    // -------------------------------------------------------------
    // v2.0 Phase 2 (B.1) — topology preflight + auto-regularization
    // -------------------------------------------------------------
    //
    // Closes audit finding `no-topology-preflight-or-auto-shunt`.
    // Runs the connectivity sweep and, unless the caller opts out,
    // gives every unreferenced subnet a high-value tie to ground —
    // the fix `docs/gotchas.md` has been asking users to type by
    // hand.
    //
    // Must run BEFORE a `PwlStateSpaceCache` is constructed: the
    // cache holds `const Graph&` / `DevicePool&` references, and
    // this appends branches to both. Appending a BRANCH (never a
    // node) leaves `state_size` and every branch-variable index
    // untouched, so nothing downstream shifts; the graph's
    // structural id correctly changes, since the topology did.
    //
    // Idempotent: once a subnet has its tie it reaches ground, so a
    // second call finds nothing.
    [[nodiscard]] pwl::PreflightReport run_preflight(
        const pwl::PreflightOptions& opts = {}) {
        if (!(opts.tie_resistance > Real{0}) ||
            !std::isfinite(opts.tie_resistance)) {
            throw std::invalid_argument(std::format(
                "run_preflight: tie_resistance must be a positive, "
                "finite value (got {}). It becomes a conductance "
                "1/R, so 0 would stamp an infinity and quietly turn "
                "the whole solution into NaN.", opts.tie_resistance));
        }
        // A magnetic island is never tied (a tie is a magnetic loss):
        // refused by name whatever `auto_regularize` says.
        pwl::require_magnetic_reference(graph_, pool_);
        if (!opts.auto_regularize) {
            return pwl::analyze_preflight(graph_, pool_, opts);
        }

        // ITERATE TO A FIXED POINT rather than applying one analysis.
        //
        // A galvanic finding covers a whole island but earns it a
        // single tie, so DC-floating sub-blocks INSIDE that island
        // are still floating once it lands — e.g. a current source
        // feeding a resistor chain, where the source conducts
        // galvanically but contributes no conductance at DC. The
        // first version of this code filtered the DC findings
        // against the galvanic ones by component membership and so
        // reported those sub-blocks as fixed while leaving them
        // singular. Re-analysing after each round makes the
        // nesting fall out for free.
        //
        // Terminates: every round ties at least one component to
        // ground, strictly reducing the number of components that
        // do not reach it. The bound is a belt-and-braces guard, not
        // a real limit.
        pwl::PreflightReport all;
        const Size max_rounds =
            static_cast<Size>(graph_.num_nodes()) + 1;
        for (Size round = 0; round < max_rounds; ++round) {
            auto found = pwl::analyze_preflight(graph_, pool_, opts);
            if (found.empty()) break;
            for (auto& f : found.findings) {
                const std::string node_key =
                    graph_.node(f.anchor_node).name.empty()
                        ? std::format("n{}", f.anchor_node)
                        : graph_.node(f.anchor_node).name;
                const std::string tie_name =
                    opts.name_prefix + node_key;
                // Branch first, THEN the pool entry — an
                // unregistered branch would make a re-run of the
                // sweep (and the assembler) throw on `kind_of`.
                const Index b_id = add_branch_(
                    tie_name, f.anchor_node, kGround,
                    topology::BranchKind::PassiveLinear);
                pool_.add_resistor(
                    b_id, models::Resistor::Params{
                        .G = Real{1} / opts.tie_resistance});
                f.inserted_resistance = opts.tie_resistance;
                f.detail += std::format(
                    " Pulsim inserted '{}' ({:g} Ω to ground).",
                    tie_name, opts.tie_resistance);
                all.findings.push_back(std::move(f));
            }
        }
        return all;
    }

    CircuitBuilder& add_capacitor(
        std::string_view name, std::string_view from,
        std::string_view to, Real C_farads,
        std::optional<Real> c0 = std::nullopt) {
        const Index from_idx = resolve_node_(from);
        const Index to_idx   = resolve_node_(to);
        const Index b_id = add_branch_(
            name, from_idx, to_idx,
            topology::BranchKind::PassiveLinear);
        pool_.add_capacitor(
            b_id, models::Capacitor::Params{C_farads});
        if (c0.has_value()) {
            initial_conditions_.emplace(b_id, *c0);
        }
        return *this;
    }

    CircuitBuilder& add_inductor(
        std::string_view name, std::string_view from,
        std::string_view to, Real L_henries,
        std::optional<Real> i0 = std::nullopt) {
        const Index from_idx = resolve_node_(from);
        const Index to_idx   = resolve_node_(to);
        const Index b_id = add_branch_(
            name, from_idx, to_idx,
            topology::BranchKind::PassiveLinear);
        pool_.add_inductor(
            b_id, models::Inductor::Params{L_henries});
        if (i0.has_value()) {
            initial_conditions_.emplace(b_id, *i0);
        }
        return *this;
    }

    /// Record (or override) an initial condition for a named
    /// capacitor or inductor branch — useful when the IC isn't
    /// known at `add_capacitor` / `add_inductor` time (e.g., set
    /// from a GUI's right-click menu after the device is dropped).
    ///
    /// Throws `std::out_of_range` if `name` doesn't match a
    /// registered branch, and `std::invalid_argument` for a branch
    /// `initial_state()` has no slot for (a resistor, a saturable
    /// permeance or any other nonlinear capacitor, ...), which it
    /// would otherwise drop without a word.
    void set_initial(std::string_view name, Real value) {
        const Index b_id = branch_id_of(name);  // throws if unknown
        if (!pool_.is_capacitor(b_id) && !pool_.is_inductor(b_id) &&
            !pool_.is_voltage_source(b_id)) {
            throw std::invalid_argument(std::format(
                "set_initial(\"{}\"): only a linear capacitor (or "
                "permeance), an inductor or a voltage source takes an "
                "initial value here; write this device's state into "
                "simulate(initial_state=...) at its node instead.",
                name));
        }
        initial_conditions_[b_id] = value;
    }

    /// Synthesise the flat initial-state vector from recorded ICs.
    /// Returns a `Vector` of size
    /// `num_nodes + num_state_branches` (the same shape
    /// `pulsim.simulate(initial_state=…)` expects). Capacitor ICs
    /// set node voltages so that v(from) - v(to) = c0 for every cap
    /// (see the walk below), with the DC voltage sources once a declared
    /// value is nonzero; inductor and source ICs land on their
    /// pool-mapped current state-vector slot.
    [[nodiscard]] pulsim::Vector initial_state() const {
        // State size: node voltages + every state-branch current.
        // We don't have a single API for "state size" — count by
        // probing the pool for each branch.
        const Index n_nodes = graph_.num_nodes();
        Index n_state_extras = 0;
        for (Index b = 0; b < graph_.num_branches(); ++b) {
            if (pool_.is_inductor(b) || pool_.is_voltage_source(b)) {
                ++n_state_extras;
            }
        }
        // Branch-form switch currents (add-branch-form-ideal-switch) start at 0.
        n_state_extras += static_cast<Index>(pool_.num_branch_switches());
        pulsim::Vector x0 = pulsim::Vector::Zero(
            static_cast<int>(n_nodes + n_state_extras));
        struct CapEdge { Index other; Real v_ab; Index branch; };
        using Adj = std::unordered_map<Index, std::vector<CapEdge>>;
        Adj cap_adj;
        std::unordered_map<Index, bool> is_from;
        for (const auto& [b_id, value] : initial_conditions_) {
            if (b_id < 0 || b_id >= graph_.num_branches()) continue;
            // Inductor / source: write into the pool-mapped state
            // column.
            if (pool_.is_inductor(b_id)) {
                const Index col = pool_.branch_var_id_for_inductor(
                    b_id, graph_);
                if (col >= 0 && col < x0.size()) {
                    x0(col) = value;
                }
            } else if (pool_.is_voltage_source(b_id)) {
                const Index col = pool_.branch_var_id_for_source(
                    b_id, graph_);
                if (col >= 0 && col < x0.size()) {
                    x0(col) = value;
                }
            } else if (pool_.is_capacitor(b_id)) {
                const auto& br = graph_.branch(b_id);
                cap_adj[br.from].push_back({br.to, value, b_id});
                cap_adj[br.to].push_back({br.from, -value, b_id});
                is_from[br.from] = true;
                is_from.try_emplace(br.to, false);
            }
            // Resistors and other kinds: silently ignored.
        }
        // A cap IC is a node-voltage DIFFERENCE, v(from) - v(to) = c0.
        // Writing c0 into the positive terminal alone zeroed the upper
        // cap of a series pair given 10 V / 10 V. Walk each group of
        // caps joined by shared nodes from ground or, when it does not
        // reach ground, from a node that is only ever a negative
        // terminal, held at 0 V (a lone floating cap keeps its old
        // placement, v(from) = c0, v(to) = 0). A loop of ICs that
        // breaks KVL is refused.
        // `refuse` false: a loop that breaks KVL returns nullopt instead.
        const auto place = [&](const Adj& adj,
                               const std::unordered_map<Index, bool>& from,
                               bool refuse)
            -> std::optional<std::unordered_map<Index, Real>> {
            std::unordered_map<Index, Real> known;
            std::vector<Index> roots;
            for (const auto& kv : from) {
                if (kv.first != kGround) roots.push_back(kv.first);
            }
            std::sort(roots.begin(), roots.end(), [&](Index a, Index b) {
                return std::pair{from.at(a), a} < std::pair{from.at(b), b};
            });
            if (adj.contains(kGround)) roots.insert(roots.begin(), kGround);
            for (const Index root : roots) {
                if (known.contains(root)) continue;
                known[root] = 0.0;
                std::vector<Index> stack{root};
                while (!stack.empty()) {
                    const Index a = stack.back();
                    stack.pop_back();
                    for (const auto& e : adj.at(a)) {
                        const Real vb = known.at(a) - e.v_ab;
                        const auto it = known.find(e.other);
                        if (it == known.end()) {
                            known[e.other] = vb;
                            stack.push_back(e.other);
                        } else if (std::abs(it->second - vb) >
                                   1e-9 * std::max(Real{1}, std::abs(vb))) {
                            if (!refuse) return std::nullopt;
                            throw std::invalid_argument(std::format(
                                "initial_state: the capacitor initial voltages "
                                "around '{}' break KVL (a loop of c0 values does "
                                "not sum to zero)",
                                name_of(e.branch)));
                        }
                    }
                }
            }
            return known;
        };
        auto known = *place(cap_adj, is_from, true);
        // A DC voltage source fixes its nodes as well (400 V across C_top
        // undeclared + C_bot at 400 V started C_top at -400 V, and the first
        // step put the midpoint at 600 V). Only when a nonzero value was declared (none, or all
        // zero: the zero start stays, as `simulate` reads an all-zero
        // vector), and only a DC source (a waveform's start value is the
        // run's). Declarations the sources contradict keep the placement
        // above (the first step then shares the source's jump by charge).
        if (std::ranges::any_of(initial_conditions_,
                                [](const auto& kv) { return kv.second != 0.0; })) {
            Adj adj = cap_adj;
            auto from = is_from;
            for (Index b = 0; b < graph_.num_branches(); ++b) {
                if (!pool_.is_voltage_source(b) ||
                    pool_.kind_of(b) !=
                        pwl::DevicePool::StoredKind::VoltageSource) {
                    continue;
                }
                const auto& br = graph_.branch(b);
                const Real V = pool_.voltage_source_params(b).V;
                adj[br.from].push_back({br.to, V, b});
                adj[br.to].push_back({br.from, -V, b});
                // a capacitor's own flags win: they pick a floating group's
                // root, so a start the sources agree with is placed as before
                from.try_emplace(br.from, true);
                from.try_emplace(br.to, false);
            }
            // an undeclared capacitor from a placed node to an unplaced one
            // keeps 0 V (the zero start's): a thermal C_th from a 25 V ambient
            // source to T_j started at -25 V and held T_j at 0 °C. Never over
            // a placed node. Ground spreads first: a node an undeclared
            // capacitor ties to ground keeps its zero start.
            const auto spread = [&](std::unordered_map<Index, Real>& kn) {
                std::vector<char> grounded(static_cast<Size>(std::max<Index>(n_nodes, 0)), 0);
                auto at_ground = [&](Index nd) { return nd < 0 || grounded[static_cast<Size>(nd)] != 0; };
                for (bool grew = true; grew;) {
                    grew = false;
                    for (Index b = 0; b < graph_.num_branches(); ++b) {
                        if (!pool_.is_capacitor(b) || initial_conditions_.contains(b)) continue;
                        const auto& br = graph_.branch(b);
                        if (br.from >= n_nodes || br.to >= n_nodes) continue;
                        if (at_ground(br.from) == at_ground(br.to)) continue;
                        const Index nd = at_ground(br.from) ? br.to : br.from;
                        if (kn.contains(nd)) continue;
                        kn[nd] = Real{0};
                        grounded[static_cast<Size>(nd)] = 1;
                        grew = true;
                    }
                }
                for (bool grew = true; grew;) {
                    grew = false;
                    for (Index b = 0; b < graph_.num_branches(); ++b) {
                        if (!pool_.is_capacitor(b) || initial_conditions_.contains(b)) continue;
                        const auto& br = graph_.branch(b);
                        if (br.from < 0 || br.to < 0) continue;   // ground: placed above
                        const auto f = kn.find(br.from), t = kn.find(br.to);
                        if ((f == kn.end()) == (t == kn.end())) continue;
                        if (f == kn.end()) kn[br.from] = t->second;
                        else kn[br.to] = f->second;
                        grew = true;
                    }
                }
            };
            if (auto with_sources = place(adj, from, false)) {
                // The capacitors' voltages without the sources (what a
                // waveform source's first step shares from, and the exact
                // engine's start: declared values, an undeclared capacitor
                // determined by them or else at 0 V), then the DC sources'
                // charge shared through them. The source walk alone left an
                // undeclared capacitor across a source "free": 400 V onto
                // C_top undeclared + C_bot at 300 V read 300 V at the
                // midpoint, the exact engine 350 V. A start the walk already
                // places so keeps its bits.
                auto caponly = known;
                spread(caponly);
                known = std::move(*with_sources);
                spread(known);
                auto at = [](const std::unordered_map<Index, Real>& kn, Index nd) {
                    const auto it = kn.find(nd);
                    return it == kn.end() ? Real{0} : it->second;
                };
                std::vector<Index> caps;
                for (Index b = 0; b < graph_.num_branches(); ++b) {
                    if (pool_.is_capacitor(b)) caps.push_back(b);
                }
                pulsim::Vector target(static_cast<int>(caps.size()));
                for (Size k = 0; k < caps.size(); ++k) {
                    const auto& br = graph_.branch(caps[k]);
                    target[static_cast<Index>(k)] = at(caponly, br.from) - at(caponly, br.to);
                }
                pulsim::Vector xn = x0;   // the inductor ICs too (a CCVS reads one)
                for (const auto& [node, v] : known) {
                    if (node >= 0 && node < n_nodes) xn(node) = v;
                }
                if (const auto y = pwl::charge_projected_nodes(graph_, pool_, caps, target, xn,
                                                               Real{0}, true)) {
                    const Real s = std::max(xn.head(n_nodes).lpNorm<Eigen::Infinity>(), Real{1});
                    for (Index nd = 0; nd < n_nodes; ++nd) {
                        if (std::abs((*y)[nd] - xn[nd]) > Real{1e-9} * s) known[nd] = (*y)[nd];
                    }
                }
            }
        }
        for (const auto& [node, v] : known) {
            if (node >= 0 && node < n_nodes) x0(node) = v;
        }
        return x0;
    }

    /// Human-readable names for every entry of the state vector the
    /// kernel solves. Returns a ``std::vector<std::string>`` of size
    /// ``pool.state_size(graph)`` — same layout the kernel uses:
    ///
    ///   * indices ``[0, num_nodes)``           → ``"V(<node_name>)"``
    ///   * indices ``[num_nodes, ..)``          → either
    ///     ``"Is(<branch_name>)"`` for voltage-source currents OR
    ///     ``"I(<branch_name>)"`` for inductor currents, placed at
    ///     the slot the pool returns from ``branch_var_id_for_*``.
    ///
    /// Unnamed nodes (rare) are reported as ``"V(n<id>)"``; unnamed
    /// branches as ``"<kind>(b<id>)"``. Useful primarily for the
    /// live scope: ``pulsim.LiveScope`` / PulsimGUI use these as
    /// human labels and to resolve ``state_idx`` for new signals
    /// registered against the running stream.
    [[nodiscard]] std::vector<std::string> state_var_names() const {
        const Index n_nodes = graph_.num_nodes();
        const std::size_t n_state =
            static_cast<std::size_t>(pool_.state_size(graph_));
        std::vector<std::string> names(n_state);
        // Node voltage slots: 0 .. n_nodes - 1.
        for (Index i = 0; i < n_nodes && static_cast<std::size_t>(i) < n_state;
              ++i) {
            const auto& nm = graph_.node(i).name;
            names[static_cast<std::size_t>(i)] =
                nm.empty()
                    ? std::string("V(n") + std::to_string(i) + ")"
                    : std::string("V(") + nm + ")";
        }
        // Branch state slots — pool tells us the column.
        for (Index b = 0; b < graph_.num_branches(); ++b) {
            std::string bname{name_of(b)};
            if (bname.empty()) {
                bname = std::string("b") + std::to_string(b);
            }
            Index col = -1;
            std::string prefix;
            if (pool_.is_voltage_source(b)) {
                col = pool_.branch_var_id_for_source(b, graph_);
                prefix = "Is(";
            } else if (pool_.is_inductor(b)) {
                col = pool_.branch_var_id_for_inductor(b, graph_);
                prefix = "I(";
            } else if (pool_.is_branch_form(b)) {
                col = pool_.branch_var_id_for_switch(b, graph_);
                prefix = "I(";
            } else {
                continue;
            }
            if (col >= 0 && static_cast<std::size_t>(col) < n_state) {
                names[static_cast<std::size_t>(col)] =
                    prefix + bname + ")";
            }
        }
        // Sanity: any still-empty slot gets a generic label so the
        // GUI never sees an empty string (would look broken).
        for (std::size_t i = 0; i < n_state; ++i) {
            if (names[i].empty()) {
                names[i] = std::string("x[") + std::to_string(i) + "]";
            }
        }
        return names;
    }

    /// Returns the recorded `{branch_id: value}` IC map (read-only
    /// view; rarely useful from Python — :meth:`initial_state` is
    /// the consumer).
    [[nodiscard]] const std::unordered_map<Index, Real>&
    initial_conditions() const noexcept {
        return initial_conditions_;
    }

    /// Control declarations the circuit carries (`ir::ControlDecl`),
    /// in declaration order; `Circuit::with_controls` adds them.
    [[nodiscard]] const std::vector<ir::ControlDecl>& controls() const noexcept {
        return controls_;
    }
    void add_control(ir::ControlDecl d) { controls_.push_back(std::move(d)); }

    /// Add a binary switched diode (Layer 5 V2's
    /// `SwitchedDiode`). The branch uses
    /// `BranchKind::Switch` (the diode behaves as a switch
    /// from the topology's perspective).
    ///
    /// `V_f` is the PSIM-style forward drop: while ON the diode is
    /// `g_on` in series with `V_f` (v = V_f + i/g_on). `V_th` is the
    /// turn-on threshold, effectively max(V_th, V_f) when V_f > 0;
    /// V_th > V_f gives a hysteresis band. OFF is plain `g_off`.
    CircuitBuilder& add_diode(
        std::string_view name, std::string_view anode,
        std::string_view cathode, Real g_on, Real g_off,
        Real V_th = Real{0}, Real V_f = Real{0}) {
        if (!(V_f >= Real{0}) || !std::isfinite(V_f)) {
            throw std::invalid_argument(std::format(
                "add_diode(\"{}\"): forward drop V_f must be a finite "
                "number >= 0 V (got {}).", name, V_f));
        }
        require_conductances_("add_diode", name, g_on, g_off);
        const Index a_idx = resolve_node_(anode);
        const Index k_idx = resolve_node_(cathode);
        const Index b_id = add_branch_(
            name, a_idx, k_idx,
            topology::BranchKind::Switch);
        pool_.add_diode(b_id, g_on, g_off, V_th, V_f);
        return *this;
    }

    /// Add a smooth-blend `IdealDiode` (Layer 4 V3's
    /// AD-driven nonlinear model). The branch uses
    /// `BranchKind::Nonlinear`.
    CircuitBuilder& add_nonlinear_diode(
        std::string_view name, std::string_view anode,
        std::string_view cathode,
        models::IdealDiode::Params params) {
        if (!(params.R_d > Real{0})) {
            throw std::invalid_argument(std::format(
                "add_nonlinear_diode(\"{}\"): R_d must be > 0 (got {}); a "
                "zero/negative slope resistance divides by zero in the diode "
                "current law and yields NaN.", name, params.R_d));
        }
        const Index a_idx = resolve_node_(anode);
        const Index k_idx = resolve_node_(cathode);
        const Index b_id = add_branch_(
            name, a_idx, k_idx,
            topology::BranchKind::Nonlinear);
        pool_.add_nonlinear_diode(b_id, params);
        return *this;
    }

    /// Add a controlled switch (drives by `switch_fn`
    /// at simulation time).
    CircuitBuilder& add_switch(
        std::string_view name, std::string_view from,
        std::string_view to, Real g_on, Real g_off) {
        require_conductances_("add_switch", name, g_on, g_off);
        const Index from_idx = resolve_node_(from);
        const Index to_idx   = resolve_node_(to);
        const Index b_id = add_branch_(
            name, from_idx, to_idx,
            topology::BranchKind::Switch);
        pool_.add_switch(b_id, g_on, g_off);
        return *this;
    }

    /// add-branch-form-ideal-switch (design D1, D6): a controlled switch
    /// in BRANCH form — its own current unknown, R_on >= 0 in series
    /// (R_on = 0: a 0 V source when ON), g_off >= 0 in parallel when OFF
    /// (g_off = 0: i = 0). Opt-in until the default flip.
    CircuitBuilder& add_ideal_switch(
        std::string_view name, std::string_view from,
        std::string_view to, Real R_on = Real{0}, Real g_off = Real{0}) {
        require_branch_values_("add_ideal_switch", name, R_on, g_off);
        const Index from_idx = resolve_node_(from);
        const Index to_idx   = resolve_node_(to);
        const Index b_id = add_branch_(
            name, from_idx, to_idx, topology::BranchKind::Switch);
        pool_.add_switch(b_id, branch_g_on_(R_on), g_off);
        pool_.set_branch_form(b_id, R_on);
        return *this;
    }

    /// add-branch-form-ideal-switch D5: a PWL diode in BRANCH form (ON:
    /// v = V_f + R_on·i; OFF: i = g_off·v), decided on its solved current
    /// while ON. `add_diode(form='branch')` in Python.
    CircuitBuilder& add_diode_branch(
        std::string_view name, std::string_view anode,
        std::string_view cathode, Real R_on = Real{0},
        Real g_off = Real{0}, Real V_th = Real{0}, Real V_f = Real{0}) {
        require_branch_values_("add_diode", name, R_on, g_off);
        require_diode_drop_("add_diode", name, V_f, "V_f");
        const Index a_idx = resolve_node_(anode);
        const Index k_idx = resolve_node_(cathode);
        const Index b_id = add_branch_(
            name, a_idx, k_idx, topology::BranchKind::Switch);
        pool_.add_diode(b_id, branch_g_on_(R_on), g_off, V_th, V_f);
        pool_.set_branch_form(b_id, R_on);
        return *this;
    }

    // -------- Power-device convenience helpers (Layer 2 V1) -----------------
    //
    // SMPS-realistic shorthands. They map to existing
    // primitives (`add_switch`, `add_diode`) but accept
    // user-friendly ohms / volts and pick sensible
    // defaults so a buck/boost/flyback prototype works
    // without parameter tuning.

    /// Add an n-channel power MOSFET: a controlled switch
    /// (drain → source) plus its INTRINSIC anti-parallel body
    /// diode (source → drain), which is on by DEFAULT.
    ///
    /// v2.0 (audit C.1, "diodo de corpo intrínseco por padrão").
    /// The body diode is not an accessory — it is part of the
    /// device, formed by the same p-n junction that makes the
    /// transistor, and no vertical power MOSFET exists without
    /// one. Leaving it out by default was wrong twice over:
    ///
    ///  * PHYSICALLY. A gate-off MOSFET in an inductive path is
    ///    R_off = 1 GΩ, so the freewheeling current has nowhere
    ///    to go and the node runs away. That is not a modelling
    ///    subtlety, it is the normal state of the low-side
    ///    device in every synchronous converter during dead
    ///    time.
    ///  * BY REVEALED PREFERENCE. This repository's own call
    ///    sites voted 54 to 17 for
    ///    `add_mosfet_with_body_diode` over bare `add_mosfet`.
    ///    A default that is overridden three times out of four
    ///    is the wrong default.
    ///
    /// The cost is nil: the PWL cache factors only the switch
    /// states a run actually visits, so an extra branch that
    /// never changes state is one more stamp, not another power
    /// of two. Measured on chains of 2–8 MOSFETs: 1.00x.
    ///
    /// Pass `body_diode = false` for a device that genuinely has
    /// none — an eGaN HEMT is the real case, since it conducts
    /// in reverse through the channel rather than through a p-n
    /// junction — or when you are modelling a bare switch.
    ///
    /// Defaults: R_on = 1 mΩ, R_off = 1 GΩ, body V_F = 0.7 V
    /// (typical for modern Si MOSFETs in SMPS applications).
    /// `V_F` is the body diode's CONDUCTION DROP (`add_diode`'s
    /// V_f, PSIM style): while on, v_SD = V_F + i/g_on. It turns
    /// on at V_F. Before 2.1 it was a turn-on threshold only.
    CircuitBuilder& add_mosfet(
        std::string_view name, std::string_view drain,
        std::string_view source,
        Real R_on  = Real{1e-3},
        Real R_off = Real{1e9},
        bool body_diode = true,
        Real V_F        = Real{0.7},
        std::string_view form = "conductance") {
        if (is_branch_form_("add_mosfet", name, form)) {
            require_branch_values_("add_mosfet", name, R_on, Real{1} / R_off);
            if (!body_diode)
                return add_ideal_switch(name, drain, source, R_on, Real{1} / R_off);
        } else {
            require_conductances_("add_mosfet", name, Real{1} / R_on,
                                  Real{1} / R_off, "R_on", "R_off", R_on, R_off);
            if (!body_diode) {
                return add_switch(name, drain, source,
                                    Real{1} / R_on,
                                    Real{1} / R_off);
            }
        }
        return add_mosfet_with_body_diode(
            name, drain, source, R_on, R_off, V_F, Real{1e3}, Real{1e-9}, form);
    }

    /// Add an n-channel power MOSFET WITH its intrinsic
    /// anti-parallel body diode. Adds two branches:
    ///   1. switch (drain → source) with R_on / R_off
    ///   2. SwitchedDiode (source → drain) with conduction
    ///      drop V_F (add_diode's V_f; v = V_F + i/g_on_diode)
    ///      that conducts during freewheeling intervals
    /// Defaults model a typical Si MOSFET: R_on = 1 mΩ,
    /// R_off = 1 GΩ, body-diode V_F = 0.7 V.
    CircuitBuilder& add_mosfet_with_body_diode(
        std::string_view name, std::string_view drain,
        std::string_view source,
        Real R_on        = Real{1e-3},
        Real R_off       = Real{1e9},
        Real V_F         = Real{0.7},
        Real g_on_diode  = Real{1e3},
        Real g_off_diode = Real{1e-9},
        std::string_view form = "conductance") {
        // form='branch': the switch is R_on in series, the body diode
        // R_on = 1/g_on_diode (g_on_diode = inf: the ideal diode).
        const bool branch =
            is_branch_form_("add_mosfet_with_body_diode", name, form);
        require_diode_drop_("add_mosfet_with_body_diode", name, V_F);
        if (branch) {
            require_branch_values_("add_mosfet_with_body_diode", name, R_on,
                                   Real{1} / R_off);
            require_branch_values_("add_mosfet_with_body_diode", name,
                                   Real{1} / g_on_diode, g_off_diode);
        } else {
            require_conductances_("add_mosfet_with_body_diode", name,
                                  Real{1} / R_on, Real{1} / R_off, "R_on",
                                  "R_off", R_on, R_off);
            require_conductances_("add_mosfet_with_body_diode", name,
                                  g_on_diode, g_off_diode, "g_on_diode",
                                  "g_off_diode");
        }
        const Index drain_idx  = resolve_node_(drain);
        const Index source_idx = resolve_node_(source);
        // Main switch (drain → source).
        const Index b_switch = add_branch_(
            name, drain_idx, source_idx,
            topology::BranchKind::Switch);
        pool_.add_switch(b_switch,
                          branch ? branch_g_on_(R_on) : Real{1} / R_on,
                          Real{1} / R_off);
        if (branch) pool_.set_branch_form(b_switch, R_on);
        // Body diode (source → drain — anti-parallel).
        const std::string body_name = std::string{name} + "_body";
        const Index b_body = add_branch_(
            body_name, source_idx, drain_idx,
            topology::BranchKind::Switch);
        pool_.add_diode(b_body, g_on_diode,
                          g_off_diode, /*V_th=*/Real{0}, /*V_f=*/V_F);
        if (branch) pool_.set_branch_form(b_body, Real{1} / g_on_diode);
        (void)name;
        return *this;
    }

    /// Add an IGBT as a single controlled switch
    /// (collector → emitter). No anti-parallel diode —
    /// discrete IGBTs typically don't include one; the
    /// user wires `add_diode(...)` separately if needed.
    /// Defaults: R_on = 10 mΩ, R_off = 1 GΩ (typical for
    /// IGBT modules).
    ///
    /// add-pwl-igbt-and-thyristor: `reverse_blocking = true` makes it a
    /// gated PWL diode (the mask bit is the gate): ON while the gate is
    /// on and i = (v_CE − V_ce0)/R_on > 0, turned on at v_CE ≥ V_on
    /// (= V_th, or max(V_th, V_ce0) when V_ce0 > 0); OFF is R_off. With
    /// `reverse_blocking = false` (and so V_ce0 = 0) it is the plain
    /// bidirectional switch, bit-identical to before.
    CircuitBuilder& add_igbt(
        std::string_view name, std::string_view collector,
        std::string_view emitter,
        Real R_on  = Real{10e-3},
        Real R_off = Real{1e9},
        Real V_ce0 = Real{0},
        bool reverse_blocking = false,
        Real V_th = Real{0},
        std::string_view form = "conductance") {
        const bool branch = is_branch_form_("add_igbt", name, form);
        if (branch && reverse_blocking) {
            throw std::invalid_argument(std::format(
                "add_igbt(\"{}\"): form='branch' with reverse_blocking=True: "
                "a gated PWL diode has no branch form (capability table "
                "kBranchFormCaps); use form='conductance'.", name));
        }
        if (branch) {
            require_branch_values_("add_igbt", name, R_on, Real{1} / R_off);
        } else {
            require_conductances_("add_igbt", name, Real{1} / R_on,
                                  Real{1} / R_off, "R_on", "R_off", R_on, R_off);
        }
        if (!(V_ce0 >= Real{0}) || !std::isfinite(V_ce0)) {
            throw std::invalid_argument(std::format(
                "add_igbt(\"{}\"): V_ce0 = {} must be a finite number >= 0 V.",
                name, V_ce0));
        }
        if (V_ce0 > Real{0} && !reverse_blocking) {
            throw std::invalid_argument(std::format(
                "add_igbt(\"{}\"): V_ce0 = {} V needs reverse_blocking=True: "
                "a knee on a switch that conducts both ways would push "
                "reverse current against the drop.", name, V_ce0));
        }
        require_finite_("add_igbt", name, "V_th", V_th);
        if (branch) return add_ideal_switch(name, collector, emitter, R_on, Real{1} / R_off);
        if (!reverse_blocking) {
            return add_switch(std::move(name),
                                std::move(collector),
                                std::move(emitter),
                                Real{1} / R_on,
                                Real{1} / R_off);
        }
        return add_gated_("add_igbt", name, collector, emitter, R_on, R_off,
                          V_ce0, V_th, models::SwitchedDiode::Gate::Held,
                          Real{0});
    }

    /// Thyristor (SCR), a latching gated PWL diode: turns on when its
    /// gate bit is on and v_AK ≥ V_on, conducts i = (v − V_f)/R_on, stays
    /// on while i > 0 with the gate on and while i > I_H once the gate is
    /// off. Turn-off is the engine's current-crossing event.
    CircuitBuilder& add_thyristor(
        std::string_view name, std::string_view anode,
        std::string_view cathode, Real R_on = Real{1e-3},
        Real R_off = Real{1e9}, Real V_f = Real{0}, Real I_H = Real{0},
        Real V_th = Real{0}) {
        return add_gated_("add_thyristor", name, anode, cathode, R_on, R_off,
                          V_f, V_th, models::SwitchedDiode::Gate::Latching,
                          I_H);
    }

    /// GTO: a gate-held gated PWL diode (its mask bit is the gate-drive
    /// state: on-drive conducts forward, off-drive turns it off).
    CircuitBuilder& add_gto(
        std::string_view name, std::string_view anode,
        std::string_view cathode, Real R_on = Real{1e-3},
        Real R_off = Real{1e9}, Real V_f = Real{0}, Real V_th = Real{0}) {
        return add_gated_("add_gto", name, anode, cathode, R_on, R_off, V_f,
                          V_th, models::SwitchedDiode::Gate::Held, Real{0});
    }

    /// TRIAC: two anti-parallel latching branches `<name>_fwd` (t1 → t2)
    /// and `<name>_rev` (t2 → t1), one gate bit each
    /// (`switch_indices_of(name)`).
    CircuitBuilder& add_triac(
        std::string_view name, std::string_view t1, std::string_view t2,
        Real R_on = Real{1e-3}, Real R_off = Real{1e9}, Real V_f = Real{0},
        Real I_H = Real{0}, Real V_th = Real{0}) {
        const std::string n{name};
        add_gated_("add_triac", n + "_fwd", t1, t2, R_on, R_off, V_f, V_th,
                   models::SwitchedDiode::Gate::Latching, I_H);
        return add_gated_("add_triac", n + "_rev", t2, t1, R_on, R_off, V_f,
                          V_th, models::SwitchedDiode::Gate::Latching, I_H);
    }

    /// The mask indices of a device: one for a switch / diode, two
    /// (`_fwd`, `_rev`) for a TRIAC.
    [[nodiscard]] std::vector<Index>
    switch_indices_of(std::string_view name) const {
        const std::string n{name};
        auto has = [&](const std::string& x) {
            return branch_index_.find(x) != branch_index_.end();
        };
        if (!has(n) && has(n + "_fwd") && has(n + "_rev")) {
            return {switch_index_of(n + "_fwd"), switch_index_of(n + "_rev")};
        }
        return {switch_index_of(name)};
    }

    /// add-in-kernel-event-losses 2.2: a loss port on a PWL switch or
    /// diode (`add_switch`, `add_mosfet` and its `<name>_body`,
    /// `add_igbt`, `add_diode`, their branch forms). Exactly one of
    /// `junction` (a thermal node: tables read at its temperature, heat
    /// deposited into it) and a finite `tj` (°C, fixed; heat deposited
    /// into `heat_node` when one is named). Refuses, naming the device:
    /// an unknown device, another kind, both or neither temperature
    /// source, `heat_node` with `junction`, table conduction without a
    /// `v_on` table. Node names are resolved when a run starts (the
    /// thermal network may be added after this call).
    void set_device_losses(thermal::DeviceLossSpec spec) {
        const std::string& n = spec.device;
        const auto hit = branch_index_.find(n);
        if (hit == branch_index_.end()) {
            throw std::invalid_argument(std::format(
                "set_device_losses(\"{}\"): no device of that name", n));
        }
        using K = pwl::DevicePool::StoredKind;
        const auto k = pool_.kind_of(hit->second);
        // a level-1 MOSFET / IGBT without a tail (Newton law): its ∫v·i only
        const bool newton = k == K::MosfetLevel1 ||
                            (k == K::IgbtLevel1 && !pool_.igbt_has_tail(hit->second));
        if (k != K::Switch && k != K::Diode && !newton) {
            throw std::invalid_argument(std::format(
                "set_device_losses(\"{}\"): a {} has no loss port; it is "
                "for PWL switches and diodes (add_switch, add_mosfet, "
                "add_igbt, add_diode) and level-1 MOSFETs / IGBTs without "
                "a tail", n, pwl::stored_kind_name(k)));
        }
        if (newton && (spec.e_on || spec.e_off || spec.v_on || !spec.junction.empty() ||
                       !spec.heat_node.empty() ||
                       spec.conduction != thermal::ConductionHeat::Electrical ||
                       spec.electrical_feedback)) {
            throw std::invalid_argument(std::format(
                "set_device_losses(\"{}\"): a {} (Newton law) has its electrical "
                "conduction energy only: give Tj= and no E_on / E_off / V_on table, "
                "junction or heat_node", n, pwl::stored_kind_name(k)));
        }
        const bool has_j = !spec.junction.empty();
        const bool has_t = !std::isnan(spec.tj);
        if (has_j == has_t) {
            throw std::invalid_argument(std::format(
                "set_device_losses(\"{}\"): give exactly one of junction= "
                "(a thermal node: closed loop) and Tj= (a fixed junction "
                "temperature: open loop); {}", n,
                has_j ? "both junction and Tj were given"
                      : "neither junction nor Tj was given"));
        }
        if (has_t && !std::isfinite(spec.tj)) {
            throw std::invalid_argument(std::format(
                "set_device_losses(\"{}\"): Tj must be finite", n));
        }
        if (has_j && !spec.heat_node.empty()) {
            throw std::invalid_argument(std::format(
                "set_device_losses(\"{}\"): heat_node goes with Tj; with "
                "junction the heat goes into the junction", n));
        }
        if (spec.conduction == thermal::ConductionHeat::Table && !spec.v_on) {
            throw std::invalid_argument(std::format(
                "set_device_losses(\"{}\"): conduction='table' needs a V_on "
                "table", n));
        }
        if (!std::isfinite(spec.dT_refresh) || !(spec.dT_refresh > 0.0)) {
            throw std::invalid_argument(std::format(
                "set_device_losses(\"{}\"): dT_refresh must be finite and > 0 "
                "(got {})", n, spec.dT_refresh));
        }
        if (spec.electrical_feedback) {
            if (!spec.closed_loop()) {
                throw std::invalid_argument(std::format(
                    "set_device_losses(\"{}\"): electrical_feedback=True "
                    "requires junction= (closed-loop thermal node), not a "
                    "fixed Tj=", n));
            }
            if (!spec.v_on) {
                throw std::invalid_argument(std::format(
                    "set_device_losses(\"{}\"): electrical_feedback=True "
                    "requires a V_on (ConductionTable) table", n));
            }
        }
        pool_.set_device_losses(std::move(spec));
    }

    /// Layer 2 V2 — two-winding linear transformer.
    /// Adds two coupled inductor branches:
    ///   * primary  (p_from → p_to)  with L_p
    ///   * secondary (s_from → s_to) with L_s
    ///   * mutual inductance M = k · √(L_p · L_s)
    /// Default k = 1 (ideal coupling, no leakage). For real
    /// transformers use k ∈ [0.9, 0.99] to model leakage.
    /// k = 0 makes the two windings independent (no
    /// transformer action — useful for testing).
    ///
    /// The transformer requires the cache to be built with
    /// dt > 0 (dynamic path); on the static path (dt = 0)
    /// the coupling has no effect and the inductors behave
    /// as open circuits, matching the standalone inductor
    /// model.
    /// |k| within 1e-12 above 1 is rounding (0.1 * 10, a square root of a ratio): read as +-1.
    [[nodiscard]] static Real round_unit_coupling_(Real k) noexcept {
        return std::abs(k) > Real{1} && std::abs(k) <= Real{1} + Real{1e-12} ? std::copysign(Real{1}, k) : k;
    }

    CircuitBuilder& add_transformer(
        std::string_view name,
        std::string_view p_from, std::string_view p_to,
        std::string_view s_from, std::string_view s_to,
        Real L_p, Real L_s, Real k = Real{1}) {
        k = round_unit_coupling_(k);   // beyond that it is refused where the run is built
        if (!(L_p > Real{0}) || !(L_s > Real{0})) {
            throw std::invalid_argument(std::format(
                "add_transformer(\"{}\"): L_p and L_s must be > 0 (got "
                "L_p={}, L_s={}); the mutual term M = k·sqrt(L_p·L_s) is NaN "
                "for non-positive inductances.", name, L_p, L_s));
        }
        const Index p_from_idx = resolve_node_(p_from);
        const Index p_to_idx   = resolve_node_(p_to);
        const Index s_from_idx = resolve_node_(s_from);
        const Index s_to_idx   = resolve_node_(s_to);

        const std::string p_name = std::string{name} + ".p";
        const Index p_branch = add_branch_(
            p_name, p_from_idx, p_to_idx,
            topology::BranchKind::PassiveLinear);
        pool_.add_inductor(
            p_branch, models::Inductor::Params{L_p});

        const std::string s_name = std::string{name} + ".s";
        const Index s_branch = add_branch_(
            s_name, s_from_idx, s_to_idx,
            topology::BranchKind::PassiveLinear);
        pool_.add_inductor(
            s_branch, models::Inductor::Params{L_s});

        pool_.add_transformer_coupling(
            p_branch, s_branch,
            models::TwoWindingTransformer::Params{
                .L_p = L_p, .L_s = L_s, .k = k});

        (void)name;
        return *this;
    }

    /// Layer 2 V17: SaturableInductor — nonlinear L(i) device
    /// integrated via Newton refresh. The branch is added as
    /// `BranchKind::Nonlinear`; assemble skips it, and the
    /// Newton refresh stamps the nonlinear trap-rule
    /// constraint per iteration.
    ///
    /// Required call sequence in run_transient:
    ///   * Pass `enable_nonlinear_refresh=True`. (This used to
    ///     name `make_combined_nonlinear_refresh(history, dt)` as
    ///     a manual alternative for non-Python callers; that
    ///     function had no call sites and has been deleted — the
    ///     one implementation is `pwl::stamp_saturable_inductor`,
    ///     which both engines call.)
    ///   * History is automatically initialized + updated by
    ///     the solver when the circuit contains saturable
    ///     inductors.
    /// Phase 4 C.1 — a charge-based nonlinear capacitor, i.e. a
    /// MOSFET's Coss: C(v) = C0 / (1 + v/V0)^m.
    ///
    /// What decides ZVS is the CHARGE Q(V) = int C dv, not the
    /// small-signal C the datasheet quotes at the operating
    /// point. For C0 = 2 nF, V0 = 25 V, m = 0.5 at 400 V those
    /// differ by 1.61x, which is the difference between a dead
    /// time that reads as clean ZVS and one that leaves the node
    /// at 209 V when the switch turns on.
    CircuitBuilder& add_nonlinear_capacitor(
        std::string_view name,
        std::string_view from, std::string_view to,
        Real C0, Real V0, Real m = Real{0.5},
        Real v_floor = Real{-0.9}) {
        models::NonlinearCapacitor::Params params{
            .C0 = C0, .V0 = V0, .m = m, .v_floor = v_floor};
        try {
            models::NonlinearCapacitor::validate(params);
        } catch (const std::invalid_argument& e) {
            throw std::invalid_argument(std::format(
                "add_nonlinear_capacitor(\"{}\"): {}", name,
                e.what()));
        }
        const Index from_idx = resolve_node_(from);
        const Index to_idx   = resolve_node_(to);
        const Index b_id = add_branch_(
            name, from_idx, to_idx,
            topology::BranchKind::Nonlinear);
        pool_.add_nonlinear_capacitor(b_id, params);
        return *this;
    }

    // ---- add-power-mosfet-datasheet-device -----------------------------
    /// A charge-based nonlinear capacitor with an explicit law (junction,
    /// `ChargeTable`, or the VDMOS C_gd closed form) — Python binds it as
    /// the `add_nonlinear_capacitor(name, n_pos, n_neg, law)` overload; see
    /// models/nonlinear_capacitor.hpp. Same device kind as the junction
    /// overload above — same history, same stamp, same engines.
    CircuitBuilder& add_nonlinear_capacitor_law(
        std::string_view name,
        std::string_view from, std::string_view to,
        const models::NonlinearCapacitor::Params& law) {
        try {
            models::NonlinearCapacitor::validate(law);
        } catch (const std::invalid_argument& e) {
            throw std::invalid_argument(std::format(
                "add_nonlinear_capacitor(\"{}\"): {}", name, e.what()));
        }
        const Index from_idx = resolve_node_(from);
        const Index to_idx   = resolve_node_(to);
        const Index b_id = add_branch_(
            name, from_idx, to_idx, topology::BranchKind::Nonlinear);
        pool_.add_nonlinear_capacitor(b_id, law);
        return *this;
    }

    /// Datasheet power MOSFET as a composite (models/power_mosfet.hpp):
    /// Level-1 channel, R_d, C_gs, C_gd(v_gd), C_ds(v_ds), R_g, optional
    /// L_s and a Shockley or Lauritzen body diode, at a run-constant T_j.
    /// Pins in the house order (drain, source, gate), as add_mosfet_level1.
    CircuitBuilder& add_power_mosfet(
        std::string_view name,
        std::string_view drain, std::string_view source,
        std::string_view gate,
        const models::PowerMosfet::Params& p) {
        using PM = models::PowerMosfet;
        PM::validate(p, name);
        const std::string n{name};
        const Real r = PM::r_of_T(p);
        PM::Record rec;
        rec.name = n;
        rec.drain = std::string{drain};
        rec.source = std::string{source};
        rec.gate = std::string{gate};
        rec.params = p;
        rec.K_eff = p.K / r;
        rec.V_T_eff = PM::V_T_of_T(p);
        rec.R_d_eff = p.R_d * r;
        const std::string dn = p.R_d > Real{0} ? n + ".d" : std::string{drain};
        const std::string gn = p.R_g > Real{0} ? n + ".g" : std::string{gate};
        const std::string sn = p.L_s > Real{0} ? n + ".s" : std::string{source};
        auto sub = [&](std::string s_) { rec.sub_elements.push_back(s_); return s_; };
        if (p.R_d > Real{0}) add_resistor(sub(n + ".rd"), drain, dn, rec.R_d_eff);
        if (p.R_g > Real{0}) add_resistor(sub(n + ".rg"), gate, gn, p.R_g);
        if (p.L_s > Real{0}) add_inductor(sub(n + ".ls"), sn, source, p.L_s);
        if (p.fq_device) {
            // add-power-mosfet-datasheet-device 5.2 (opt-in): the channel,
            // C_gd, C_ds and the body diode are ONE f/q device on d', s', g'
            auto [model, prm] = models::power_mosfet_device::make_model(
                models::power_mosfet_device::core_of(rec));
            add_external_device(sub(n), {dn, sn, gn}, std::move(model), std::move(prm),
                                /*check=*/false, /*debug_jacobian=*/false, /*record=*/true);
            const Index device = branch_id_of(n);
            if (p.C_gs > Real{0}) add_capacitor(sub(n + ".cgs"), gn, sn, p.C_gs);
            power_mosfets_.emplace(device, std::move(rec));
            return *this;
        }
        add_mosfet_level1(sub(n), dn, sn, gn, rec.K_eff, rec.V_T_eff,
                          p.lambda, p.kappa, /*with_body_diode=*/false);
        const Index channel = branch_id_of(n);
        if (p.C_gs > Real{0}) add_capacitor(sub(n + ".cgs"), gn, sn, p.C_gs);
        auto add_cap = [&](const PM::Capacitance& c, const std::string& cn,
                           const std::string& a, const std::string& b) {
            if (const Real* x = std::get_if<Real>(&c)) {
                if (*x > Real{0}) add_capacitor(sub(cn), a, b, *x);
            } else {
                add_nonlinear_capacitor_law(
                    sub(cn), a, b,
                    std::get<models::NonlinearCapacitor::Params>(c));
            }
        };
        add_cap(p.C_gd, n + ".cgd", gn, dn);
        add_cap(p.C_ds, n + ".cds", dn, sn);
        if (p.body == PM::BodyDiode::Shockley) {
            const auto& d = p.shockley;
            add_shockley_diode(sub(n + "_body"), sn, dn,
                               d.I_S, d.n, d.V_T, d.G_min, d.BV);
        } else if (p.body == PM::BodyDiode::Lauritzen) {
            const auto& d = p.lauritzen;
            add_lauritzen_diode(sub(n + "_body"), sn, dn,
                                d.I_S, d.n, d.V_T, d.tau, d.T_M, d.G_min);
        }
        power_mosfets_.emplace(channel, std::move(rec));
        return *this;
    }

    /// A composite built from existing kinds by an authoring helper (the
    /// DC machine of add-mna-native-machines, D2): its `kind`, `name`, the
    /// member whose `components()` entry stands for it (`anchor`) and the
    /// members in build order. Metadata only: no stamp reads it.
    struct CompositeRecord {
        std::string kind;
        std::string name;
        std::string anchor;
        std::vector<std::string> members;
    };

    /// Record a composite; every member (the anchor included) must already
    /// exist. Refused by name otherwise or when `name` is already recorded.
    CircuitBuilder& record_composite(std::string_view kind, std::string_view name,
                                     std::string_view anchor,
                                     std::vector<std::string> members) {
        for (const auto& c : composites_) {
            if (c.name == name) {
                throw std::invalid_argument(std::format(
                    "record_composite(\"{}\"): already recorded as a {}",
                    name, c.kind));
            }
        }
        if (std::find(members.begin(), members.end(), anchor) == members.end()) {
            throw std::invalid_argument(std::format(
                "record_composite(\"{}\"): the anchor \"{}\" is not a member",
                name, anchor));
        }
        for (const auto& m : members) {
            if (branch_index_.find(m) == branch_index_.end()) {
                throw std::invalid_argument(std::format(
                    "record_composite(\"{}\"): no device named \"{}\"",
                    name, m));
            }
        }
        if (kind == "dc_machine") check_dc_machine_record_(name, anchor, members);
        composites_.push_back(CompositeRecord{std::string{kind}, std::string{name},
                                              std::string{anchor}, std::move(members)});
        return *this;
    }

    [[nodiscard]] const std::vector<CompositeRecord>& composites() const noexcept {
        return composites_;
    }

private:
    // components() reads a dc_machine's parameters from its members, so a
    // record (hand-written YAML included) must name members of the right kind.
    void check_dc_machine_record_(std::string_view name, std::string_view anchor,
                                  const std::vector<std::string>& members) const {
        using SK = pwl::DevicePool::StoredKind;
        const std::string n{name};
        if (anchor != n + ".em") {
            throw std::invalid_argument(std::format(
                "record_composite(\"{}\"): a dc_machine's anchor is \"{}.em\", not \"{}\"",
                name, name, anchor));
        }
        struct Want { const char* sfx; SK kind; bool required; };
        for (const Want w : {Want{".ra", SK::Resistor, false}, Want{".la", SK::Inductor, true},
                             Want{".em", SK::IdealTransformer, true},
                             Want{".j", SK::Capacitor, true}, Want{".b", SK::Resistor, false},
                             Want{".tl", SK::CurrentSource, false}}) {
            const std::string m = n + w.sfx;
            const bool listed = std::find(members.begin(), members.end(), m) != members.end();
            if (!listed) {
                if (w.required) {
                    throw std::invalid_argument(std::format(
                        "record_composite(\"{}\"): a dc_machine needs the member \"{}\"",
                        name, m));
                }
                continue;
            }
            if (pool_.kind_of(branch_index_.at(m)) != w.kind) {
                throw std::invalid_argument(std::format(
                    "record_composite(\"{}\"): member \"{}\" has the wrong kind for a dc_machine",
                    name, m));
            }
        }
        for (const auto& m : members) {
            if (!m.starts_with(n + ".")) {
                throw std::invalid_argument(std::format(
                    "record_composite(\"{}\"): \"{}\" is not a dc_machine sub-element",
                    name, m));
            }
        }
    }

public:

    /// The power-MOSFET record whose channel is `branch_id`, or nullptr.
    [[nodiscard]] const models::PowerMosfet::Record*
    power_mosfet_record(Index branch_id) const {
        const auto it = power_mosfets_.find(branch_id);
        return it == power_mosfets_.end() ? nullptr : &it->second;
    }

    CircuitBuilder& add_saturable_inductor(
        std::string_view name,
        std::string_view from, std::string_view to,
        Real L_0, Real I_sat,
        Real L_residual = Real{0}) {
        if (!(I_sat > Real{0})) {
            throw std::invalid_argument(std::format(
                "add_saturable_inductor(\"{}\"): I_sat must be > 0 (got {}); "
                "the saturation ratio i_L/I_sat divides by zero otherwise and "
                "yields NaN.", name, I_sat));
        }
        models::SaturableInductor::Params p;
        p.L_0 = L_0;
        p.I_sat = I_sat;
        p.L_residual = L_residual;
        return add_saturable_inductor_params_(name, from, to, p);
    }

    /// add-external-device-abi: an instance of an external model (a law
    /// from a model library, `xdev::load_model`). `nodes` are its pins in
    /// the model's pin order. The model's contract is CHECKED here
    /// (`xdev::check_contract`, refusals name the device) unless `check`
    /// is false; `debug_jacobian` re-checks the Jacobian at every
    /// evaluation of the run; `record` traces its readings (pin currents,
    /// power, named outputs) at every accepted step (res.device_output).
    /// Branches: `name` (pin 0 → pin 1), carrying
    /// internal unknown 0 if any; `name#k` for internal unknown k ≥ 1.
    CircuitBuilder& add_external_device(
        std::string_view name, const std::vector<std::string>& nodes,
        std::shared_ptr<const xdev::Model> model, std::vector<Real> params,
        bool check = true, bool debug_jacobian = false, bool record = false) {
        auto inst = std::make_shared<const xdev::Instance>(
            std::string(name), std::move(model), std::move(params), debug_jacobian);
        const auto& d = inst->model().d();
        if (nodes.size() != d.n_pins || d.n_pins < 2) {
            throw std::invalid_argument(std::format(
                "add_external_device(\"{}\"): model '{}' has {} pins, got {} nodes "
                "(a device needs at least 2 pins)", name, inst->model().name(),
                d.n_pins, nodes.size()));
        }
        if (check) xdev::check_contract(*inst);
        pwl::DevicePool::ExternalDeviceParams p;
        p.inst = inst;
        p.record = record;
        for (const auto& n : nodes) p.pins.push_back(resolve_node_(n));
        const std::size_t nb = std::max<std::size_t>(1, d.n_internal);
        for (std::size_t k = 0; k < nb; ++k) {
            const std::string bn = k == 0 ? std::string(name) : std::format("{}#{}", name, k);
            p.branches.push_back(add_branch_(bn, p.pins[0], p.pins[1],
                                             topology::BranchKind::Nonlinear));
        }
        pool_.add_external_device(std::move(p));
        return *this;
    }

    /// Shared tail of the three saturable-inductor entry points
    /// (analytic atan, explicit table, gapped core): one Nonlinear
    /// branch on the inductor numbering, whatever the law.
    CircuitBuilder& add_saturable_inductor_params_(
        std::string_view name,
        std::string_view from, std::string_view to,
        const models::SaturableInductor::Params& p) {
        const Index from_idx = resolve_node_(from);
        const Index to_idx   = resolve_node_(to);
        const Index b_id = add_branch_(
            name, from_idx, to_idx,
            topology::BranchKind::Nonlinear);
        pool_.add_saturable_inductor(b_id, p);
        return *this;
    }

    /// Couple two EXISTING linear inductors by name with coefficient
    /// k, exactly as `add_transformer` couples the pair it creates.
    /// This is the method `pulsim.add_flyback` had always called
    /// behind `hasattr(builder, "add_inductor_coupling")` — and it
    /// did not exist, so the factory built two UNCOUPLED inductors
    /// and its test, which counts branches, passed. Both branches
    /// must be plain (linear) inductors: the coupling lives in the
    /// linear assembly and a saturable inductor never reaches it —
    /// its Jacobian would be coupled and its history would not.
    /// k in [-1, 1], the range of add_transformer (a negative k is the
    /// second winding reversed; it was refused here only by convention).
    CircuitBuilder& add_inductor_coupling(
        std::string_view name_a, std::string_view name_b, Real k) {
        k = round_unit_coupling_(k);
        if (!(k >= Real{-1}) || !(k <= Real{1})) {
            throw std::invalid_argument(std::format(
                "add_inductor_coupling(\"{}\", \"{}\"): k must be in "
                "[-1, 1] (got {}); a negative k is the second winding "
                "reversed.", name_a, name_b, k));
        }
        const Index a = branch_id_of(name_a);
        const Index b = branch_id_of(name_b);
        if (a < 0 || b < 0) {
            throw std::invalid_argument(std::format(
                "add_inductor_coupling(\"{}\", \"{}\"): no branch named "
                "'{}'.", name_a, name_b, a < 0 ? name_a : name_b));
        }
        if (a == b) {
            throw std::invalid_argument(std::format(
                "add_inductor_coupling(\"{}\"): an inductor cannot be "
                "coupled to itself.", name_a));
        }
        for (const auto [id, nm] : {std::pair{a, name_a}, std::pair{b, name_b}}) {
            if (!pool_.is_registered(id) ||
                pool_.kind_of(id) != pwl::DevicePool::StoredKind::Inductor) {
                throw std::invalid_argument(std::format(
                    "add_inductor_coupling: '{}' is not a linear inductor. "
                    "Only plain inductors can be magnetically coupled "
                    "through this API; for a saturating core use the "
                    "saturable transformer.", nm));
            }
        }
        pool_.add_transformer_coupling(
            a, b,
            models::TwoWindingTransformer::Params{
                .L_p = pool_.inductor_params(a).L,
                .L_s = pool_.inductor_params(b).L,
                .k = k});
        return *this;
    }

    /// Layer 2 V16: N-winding transformer (N ≥ 2, no ceiling). Each
    /// winding is added as a regular `Inductor` branch, and
    /// the N·(N−1)/2 pair-wise couplings are registered with
    /// the existing `transformer_couplings_` mechanism — a
    /// multi-winding transformer is mathematically equivalent
    /// to all pair-wise 2-winding couplings between its
    /// windings.
    ///
    /// `windings` is a list of `(from_node, to_node, L_i)`
    /// tuples. `k_ij` is the full N×N coupling matrix (only
    /// the upper triangle is read; diagonal entries are
    /// ignored). Defaults to k_ij = 1 for all off-diagonals
    /// if `k_matrix` is empty.
    struct WindingSpec {
        std::string from;
        std::string to;
        Real L;
    };

    CircuitBuilder& add_multi_winding_transformer(
        std::string_view name,
        const std::vector<WindingSpec>& windings,
        const std::vector<std::vector<Real>>& k_matrix = {}) {
        const Size N = windings.size();
        if (N < 2) {
            throw std::invalid_argument(std::format(
                "add_multi_winding_transformer(\"{}\"): a transformer has "
                "at least 2 windings (got {}).", name, N));
        }
        // The old [2, 6] ceiling was an argument check with nothing
        // behind it — the coupling registry has always been an
        // unbounded vector. What DOES need checking is whether the
        // requested couplings describe a transformer that can exist:
        // the inductance matrix must be positive semi-definite, or
        // the stored energy ½ iᵀ M i goes negative and the circuit is
        // an oscillator with no physics behind it. Refuse by name.
        {
            models::MultiWindingTransformer::Params mp;
            for (const auto& w : windings) mp.L_i.push_back(w.L);
            mp.k_ij = k_matrix;
            for (Size i = 0; i < N; ++i) {
                for (Size j = i + 1; j < N; ++j) {
                    if (!k_matrix.empty() && i < k_matrix.size()
                        && j < k_matrix[i].size()) {
                        const Real k = k_matrix[i][j];
                        if (!(k >= Real{0}) || !(k <= Real{1})) {
                            throw std::invalid_argument(std::format(
                                "add_multi_winding_transformer(\"{}\"): "
                                "k[{}][{}] = {} is outside [0, 1]; reverse a "
                                "winding for a negative coupling.",
                                name, i, j, k));
                        }
                        if (j < k_matrix.size() && i < k_matrix[j].size()
                            && std::abs(k_matrix[j][i] - k) > Real{1e-12}
                            && k_matrix[j][i] != Real{0}) {
                            throw std::invalid_argument(std::format(
                                "add_multi_winding_transformer(\"{}\"): the "
                                "coupling matrix is not symmetric at ({}, {}): "
                                "{} vs {}.", name, i, j, k, k_matrix[j][i]));
                        }
                    }
                }
            }
            const Real pivot =
                models::MultiWindingTransformer::min_relative_pivot(mp);
            if (!(pivot > Real{1e-12})) {
                throw std::invalid_argument(std::format(
                    "add_multi_winding_transformer(\"{}\"): these couplings "
                    "are not realisable — the inductance matrix is not "
                    "positive definite (smallest relative pivot {:.3e}). "
                    "Three windings with k12 = k13 = 1 and k23 < 1 is the "
                    "classic case: a flux that links 1 with 2 and 1 with 3 "
                    "completely must link 2 with 3 completely too. Lower "
                    "the tight couplings or raise the loose one.",
                    name, pivot));
            }
        }
        // Add each winding as a regular inductor branch.
        std::vector<Index> branch_ids;
        branch_ids.reserve(N);
        Size winding_idx = 0;
        for (const auto& w : windings) {
            if (!(w.L > Real{0})) {
                throw std::invalid_argument(std::format(
                    "add_multi_winding_transformer(\"{}\"): every winding "
                    "inductance must be > 0 (got {}); pair-wise couplings use "
                    "sqrt(L_i·L_j), which is NaN for non-positive L.",
                    name, w.L));
            }
            const Index from_idx = resolve_node_(w.from);
            const Index to_idx   = resolve_node_(w.to);
            const std::string winding_name =
                std::string{name} + ".w" + std::to_string(winding_idx++);
            const Index b = add_branch_(
                winding_name, from_idx, to_idx,
                topology::BranchKind::PassiveLinear);
            pool_.add_inductor(
                b, models::Inductor::Params{w.L});
            branch_ids.push_back(b);
        }
        // Register all pair-wise 2-winding couplings.
        for (Size i = 0; i < N; ++i) {
            for (Size j = i + 1; j < N; ++j) {
                Real k_ij = Real{1};   // default tight coupling
                if (!k_matrix.empty() &&
                        i < k_matrix.size() &&
                        j < k_matrix[i].size()) {
                    k_ij = k_matrix[i][j];
                }
                pool_.add_transformer_coupling(
                    branch_ids[i], branch_ids[j],
                    models::TwoWindingTransformer::Params{
                        .L_p = windings[i].L,
                        .L_s = windings[j].L,
                        .k   = k_ij});
            }
        }
        return *this;
    }

    // -------- Accessors ----------------------------------------------------

    [[nodiscard]] const topology::Graph& graph() const noexcept {
        return graph_;
    }

    [[nodiscard]] const pwl::DevicePool& pool() const noexcept {
        return pool_;
    }

    /// Non-const pool accessor (v1.4.0). Required by
    /// `PwlStateSpaceCache::refactor_parametric` which mutates the
    /// pool's per-device values to drive a parameter sweep / Monte
    /// Carlo. Existing const-`pool()` consumers (the vast majority)
    /// are unaffected; this overload is picked only when the caller
    /// has a non-const builder reference.
    [[nodiscard]] pwl::DevicePool& pool() noexcept {
        return pool_;
    }

    [[nodiscard]] Size num_branches() const noexcept {
        return graph_.num_branches();
    }

    /// User-supplied name for `branch_id`. Set automatically by every
    /// `add_*` call; consumed by `schematic_rendering` to label
    /// components in the rendered SVG. Returns an empty view if the
    /// branch was never registered.
    [[nodiscard]] std::string_view name_of(Index branch_id) const {
        const auto it = branch_names_.find(branch_id);
        if (it == branch_names_.end()) return std::string_view{};
        return it->second;
    }

    /// Inverse of `name_of`: lookup the branch_id for a user-supplied
    /// component name (the first argument of every `add_*` call).
    /// Used by v1.4.0's parametric refactor pipeline
    /// (`PwlStateSpaceCache::refactor_parametric`) to translate
    /// user-facing param strings like `"L_out"` into the branch_id
    /// the pool's `update_*` mutators consume.
    ///
    /// Throws `std::out_of_range` if `name` was never registered.
    /// O(num_branches) per call; cache the result if calling in a
    /// hot loop.
    [[nodiscard]] Index branch_id_of(std::string_view name) const {
        // O(1) through the name index (v2.0). The scan below is
        // kept only as the alias/miss path.
        const auto hit = branch_index_.find(name);
        if (hit != branch_index_.end()) {
            return hit->second;
        }
        for (const auto& [b_id, n] : branch_names_) {
            if (n == name) return b_id;
        }
        // Alias fallback (Node aliases not allowed here; only
        // Branch-kind aliases resolve to a branch id).
        const auto a_it = aliases_.find(std::string{name});
        if (a_it != aliases_.end() &&
            a_it->second.kind == AliasKind::Branch) {
            return branch_id_of(a_it->second.target);
        }
        throw std::out_of_range(std::format(
            "CircuitBuilder::branch_id_of: component name \"{}\" "
            "was never registered", name));
    }

    /// Bit position of `name` in the `SwitchStateMask` produced by
    /// `switch_fn(t)`. Counts only `BranchKind::Switch` branches, in
    /// builder-call order (which matches Layer 4's enumeration).
    ///
    /// PulsimGUI's compat shim used to reconstruct this map by hand
    /// (`pending_gate_signals`) — exposing it here lets the GUI drop
    /// ~150 lines of bookkeeping.
    ///
    /// Throws `std::out_of_range` if `name` isn't registered, or if
    /// `name` refers to a non-switching branch (passive / source /
    /// nonlinear).
    [[nodiscard]] Index switch_index_of(std::string_view name) const {
        const Index b_id = branch_id_of(name);  // throws if unknown
        const auto& br = graph_.branch(b_id);
        if (br.kind != topology::BranchKind::Switch) {
            throw std::out_of_range(std::format(
                "CircuitBuilder::switch_index_of: branch \"{}\" is "
                "not a switching device (kind={})",
                name, branch_kind_name_(br.kind)));
        }
        // Count Switch-kind branches with id < b_id.
        Index idx = 0;
        for (Index i = 0; i < b_id; ++i) {
            if (graph_.branch(i).kind == topology::BranchKind::Switch) {
                ++idx;
            }
        }
        return idx;
    }

    /// Lightweight POD describing one registered device. Returned by
    /// `devices()` — useful for GUI introspection and the
    /// "enumerate every component" pattern that PulsimGUI hits often.
    struct DeviceInfo {
        std::string              name;
        std::string              kind;       // BranchKind name
        std::vector<std::string> terminals;  // node names (from, to)
    };

    /// Enumerate every device the builder has accepted, in `add_*`
    /// call order. Anonymous branches (no name) are skipped — they
    /// only come from internal helpers (snubber RC expansion,
    /// transformer parallel branches, …) that the caller didn't name.
    [[nodiscard]] std::vector<DeviceInfo> devices() const {
        std::vector<DeviceInfo> out;
        out.reserve(static_cast<std::size_t>(graph_.num_branches()));
        for (Index b_id = 0; b_id < graph_.num_branches(); ++b_id) {
            const auto name_view = name_of(b_id);
            if (name_view.empty()) continue;
            const auto& br = graph_.branch(b_id);
            DeviceInfo info;
            info.name = std::string(name_view);
            info.kind = branch_kind_name_(br.kind);
            info.terminals = {
                node_name_or_ground_(br.from),
                node_name_or_ground_(br.to),
            };
            out.push_back(std::move(info));
        }
        return out;
    }

    /// Look up a previously-registered node by name. Throws
    /// `std::out_of_range` if not found. The "gnd" alias is
    /// handled here too. Any caller-registered alias from
    /// :meth:`set_alias` resolves transparently.
    [[nodiscard]] Index node_id_of(std::string_view name) const {
        if (is_ground_alias_(name)) {
            return graph_.ground();
        }
        const auto it = node_map_.find(name);
        if (it != node_map_.end()) {
            return it->second;
        }
        // Fall back to alias resolution before raising.
        const auto a_it = aliases_.find(std::string{name});
        if (a_it != aliases_.end() &&
            a_it->second.kind == AliasKind::Node) {
            return node_id_of(a_it->second.target);
        }
        throw std::out_of_range(std::format(
            "CircuitBuilder::node_id_of: node \"{}\" was never "
            "registered",
            name));
    }

    /// `set_alias` / `aliases` / `AliasKind` — add-python-builder-
    /// ergonomics (v1.5). Lets the GUI attach human-readable node
    /// or branch names to round-trip through pulsim files without
    /// maintaining a parallel registry.
    enum class AliasKind : std::uint8_t { Node, Branch };
    struct AliasTarget {
        AliasKind   kind;
        std::string target;  // canonical name in node_map_ or
                              // branch_names_.
    };

    /// Register a human-readable alias for an existing node or
    /// branch. Exactly one of ``node`` / ``branch`` must be
    /// non-empty. The alias name SHALL NOT collide with an existing
    /// canonical name. Empty inputs raise ``std::invalid_argument``.
    void set_alias(std::string_view human_name,
                   std::optional<std::string_view> node,
                   std::optional<std::string_view> branch) {
        if (human_name.empty()) {
            throw std::invalid_argument(
                "set_alias: human_name must be non-empty.");
        }
        const bool has_node = node.has_value() && !node->empty();
        const bool has_branch = branch.has_value() && !branch->empty();
        if (has_node == has_branch) {
            throw std::invalid_argument(
                "set_alias: pass exactly one of node= or branch=.");
        }
        // Collision check against canonical names.
        if (node_map_.contains(std::string{human_name})) {
            throw std::invalid_argument(std::format(
                "set_alias: \"{}\" is already a canonical node name.",
                human_name));
        }
        // Branch-name canonical check via the existing helper.
        try {
            (void)branch_id_of(human_name);
            throw std::invalid_argument(std::format(
                "set_alias: \"{}\" is already a canonical branch / "
                "device name.",
                human_name));
        } catch (const std::out_of_range&) {
            // Good: not a registered branch name.
        }
        AliasKind kind = has_node ? AliasKind::Node : AliasKind::Branch;
        std::string target = has_node ? std::string{*node}
                                       : std::string{*branch};
        aliases_[std::string{human_name}] = AliasTarget{kind,
                                                         std::move(target)};
    }

    /// Read-only access to the registered alias map. Bound to
    /// Python as ``{human_name: (kind, target)}``.
    [[nodiscard]] const std::unordered_map<std::string, AliasTarget>&
    aliases() const noexcept {
        return aliases_;
    }

    /// Schematic placement hint for a named component (`add-schematic-renderer-v2`).
    struct PositionHint {
        std::optional<int>  layer;
        std::optional<int>  slot;
        std::optional<Real> x;
        std::optional<Real> y;
    };

    /// Attach a schematic placement hint to component `name`.
    /// Accepts grid (`layer`, `slot`) and/or absolute (`x`, `y`) coordinates.
    CircuitBuilder& set_position(
        std::string_view name,
        std::optional<int>  layer = std::nullopt,
        std::optional<int>  slot  = std::nullopt,
        std::optional<Real> x     = std::nullopt,
        std::optional<Real> y     = std::nullopt) {
        if (name.empty()) {
            throw std::invalid_argument(
                "set_position: component name must not be empty");
        }
        if (!has_component_(name)) {
            throw std::invalid_argument(std::format(
                "set_position: no component named \"{}\" (add it first)", name));
        }
        position_hints_[std::string{name}] = PositionHint{layer, slot, x, y};
        return *this;
    }

    /// A branch named `name`, or one of its parts (`name.<part>`, `name_<part>`).
    [[nodiscard]] bool has_component_(std::string_view name) const {
        if (branch_index_.find(name) != branch_index_.end()) return true;
        // Composites register only parts: `name.p` (transformers), `name_fwd` /
        // `name_rev` (TRIAC), `name_a` / `name_J` (machines).
        // shortcut: "R1" passes when only "R1_x" exists; a per-composite name list would be exact.
        for (const auto& [n, _] : branch_index_) {
            if (n.size() > name.size() && n.starts_with(name)
                    && (n[name.size()] == '.' || n[name.size()] == '_')) return true;
        }
        return false;
    }

    /// Read-only access to component schematic placement hints.
    [[nodiscard]] const std::unordered_map<std::string, PositionHint>&
    component_position_hints() const noexcept {
        return position_hints_;
    }

    /// Role hint for `node_id`: `"ground"` for ground, `"internal"` otherwise.
    [[nodiscard]] std::string node_position_hint(Index node_id) const {
        if (node_id == topology::Graph::ground()) {
            return "ground";
        }
        return "internal";
    }

    /// add-probes-and-recorders 7.4: probes declared on the circuit, in
    /// declaration order (they travel with clone / ir::Circuit / to_yaml).
    /// Stored as given: the caller validates (record::declare_probe).
    void declare_probe(std::string name) {
        if (std::find(probes_.begin(), probes_.end(), name) == probes_.end()) {
            probes_.push_back(std::move(name));
        }
    }
    [[nodiscard]] const std::vector<std::string>& probes() const noexcept { return probes_; }

    /// add-variable-nominal-and-units 2.1: a declared magnitude of one
    /// unknown (stored by canonical name, so a renumbering keeps it). Phase 2
    /// stores it; the fixed engine's transient Newton step test reads it (5.2).
    struct Nominal {
        std::string name;    // canonical node or device name
        bool node = true;    // a node's across value, else a device's state branch
        Real value = 1.0;
        Real through = 0.0;  // a node's residual-row scale (0: the rho rule decides)
    };
    /// `set_nominal("out", 400)`, `set_nominal("L1", 20)` (its current),
    /// `"v(out)"` / `"i(L1)"` as aliases, `through=` a node's KCL-row scale.
    /// Refuses a value that is not finite and > 0, an unknown name, ground,
    /// a name that is both a node and a device, and a device without a state
    /// branch (by name). A second call on the same name replaces the first.
    void set_nominal(std::string_view name, Real value, std::optional<Real> through = std::nullopt) {
        // 1e-30 .. 1e30: also refuses subnormals; a magnitude outside is a typing mistake
        const auto bad = [](Real x) { return !(std::isfinite(x) && x >= Real{1e-30} && x <= Real{1e30}); };
        if (bad(value) || (through && bad(*through))) {
            throw std::invalid_argument(std::format(
                "set_nominal(\"{}\", {}{}): a nominal is a magnitude between 1e-30 and 1e30", name, value,
                through ? std::format(", through={}", *through) : std::string{}));
        }
        auto d = nominal_target_(name);
        if (d.node) {
            d.through = through.value_or(Real{0});
        } else {
            if (through) {
                throw std::invalid_argument(std::format(
                    "set_nominal(\"{}\"): through= is a node's residual scale; a device "
                    "takes one value (its state's)", name));
            }
            if (state_column_(branch_id_of(d.name)) < 0) {
                throw NetlistError(d.name, "", std::format(
                    "set_nominal(\"{0}\"): \"{0}\" has no state; set the nominal on its nodes",
                    d.name));
            }
        }
        d.value = value;
        graph_.note_nominal_declared(std::format("{}({})", d.node ? 'v' : 'i', d.name));
        for (auto& x : nominals_) {
            if (x.name == d.name && x.node == d.node) { x = std::move(d); return; }
        }
        nominals_.push_back(std::move(d));
    }
    /// The declared nominal of `name` (same spellings as set_nominal), or none.
    [[nodiscard]] std::optional<Real> nominal_of(std::string_view name) const {
        const auto d = nominal_target_(name, "nominal_of");
        for (const auto& x : nominals_) {
            if (x.name == d.name && x.node == d.node) return x.value;
        }
        return std::nullopt;
    }
    [[nodiscard]] const std::vector<Nominal>& nominals() const noexcept { return nominals_; }

    /// The lowered nominal tables (design 5.1 / 5.2): `nu` one per unknown
    /// (state layout: nodes, then branch currents), `rho` one per residual
    /// row. Both empty when nothing is declared; else ones except where a
    /// declaration (or the rho rule) sets them. A node's KCL row takes its
    /// `through=`, else the largest declared current nominal of a branch
    /// incident on it, else nu_v x 1 S; a branch's own row (a voltage
    /// equation) takes the larger nu of its two pins.
    /// Derived nominals (with `node_unit`, one per node, as ir::Circuit passes it): a node
    /// with no declaration takes the largest nominal declared on a node of the same unit
    /// that it reaches through devices, not through ground (declare a converter's DC bus
    /// and its switch, phase and rectifier nodes follow; a control or thermal node, or a
    /// part behind a transformer, does not); a node's row likewise takes the largest
    /// current nominal declared in its network when none touches it. Example 22 (a PFC + six-step drive) with the bus
    /// alone declared left its motor phases at 1 V: their weak island failed the Newton
    /// step test by 1e-9 V and 0.34 % of the solves ran to the budget.
    struct NominalTables { std::vector<Real> nu, rho; };
    [[nodiscard]] NominalTables nominal_tables(std::span<const std::string_view> node_unit = {}) const {
        NominalTables t;
        if (nominals_.empty()) return t;
        const auto n = static_cast<std::size_t>(pool_.state_size(graph_));
        t.nu.assign(n, Real{1});
        std::vector<Real> incident(n, Real{0});
        const auto n_nodes = static_cast<std::size_t>(graph_.num_nodes());
        const bool derive = node_unit.size() == n_nodes;
        std::vector<Index> up(derive ? n_nodes : 0);   // the networks: nodes joined not through ground
        std::iota(up.begin(), up.end(), Index{0});
        const auto root = [&](Index i) {
            while (up[static_cast<std::size_t>(i)] != i) {
                i = up[static_cast<std::size_t>(i)] = up[static_cast<std::size_t>(up[static_cast<std::size_t>(i)])];
            }
            return i;
        };
        if (derive) {
            for (Index b = 0; b < graph_.num_branches(); ++b) {
                const auto& br = graph_.branch(b);
                if (br.from == topology::Graph::ground() || br.to == topology::Graph::ground()) continue;
                up[static_cast<std::size_t>(root(br.from))] = root(br.to);
            }
            std::vector<char> declared(n_nodes, 0);
            for (const auto& d : nominals_) {
                if (d.node) declared[static_cast<std::size_t>(node_id_of(d.name))] = 1;
            }
            for (std::size_t i = 0; i < n_nodes; ++i) {
                if (declared[i] || node_unit[i] == "?") continue;   // an unknown unit follows nothing
                Real best = Real{0};
                for (const auto& d : nominals_) {
                    if (!d.node) continue;
                    const auto j = static_cast<std::size_t>(node_id_of(d.name));
                    if (node_unit[j] == node_unit[i]
                        && root(static_cast<Index>(j)) == root(static_cast<Index>(i))) {
                        best = std::max(best, d.value);
                    }
                }
                if (best > Real{0}) t.nu[i] = best;
            }
        }
        for (const auto& d : nominals_) {
            if (d.node) {
                t.nu[static_cast<std::size_t>(node_id_of(d.name))] = d.value;
                continue;
            }
            const Index b = branch_id_of(d.name);
            t.nu[static_cast<std::size_t>(state_column_(b))] = d.value;
            const auto& br = graph_.branch(b);
            for (const Index p : {br.from, br.to}) {
                if (p == topology::Graph::ground()) continue;
                auto& m = incident[static_cast<std::size_t>(p)];
                m = std::max(m, d.value);
            }
        }
        t.rho = t.nu;
        for (Index i = 0; i < graph_.num_nodes(); ++i) {
            const auto k = static_cast<std::size_t>(i);
            if (incident[k] > Real{0}) t.rho[k] = incident[k];
        }
        // derived: a node no declared current touches takes the largest one declared in its
        // network on a node of its unit (a rectifier's p / n behind the diodes follow the
        // source's current: with nu_v x 1 S their rows read 1e7 times too large at 10 uA)
        for (std::size_t k = 0; derive && k < n_nodes; ++k) {
            if (incident[k] > Real{0} || node_unit[k] == "?") continue;
            Real best = Real{0};
            for (std::size_t j = 0; j < n_nodes; ++j) {
                if (incident[j] > Real{0} && node_unit[j] == node_unit[k]
                    && root(static_cast<Index>(j)) == root(static_cast<Index>(k))) {
                    best = std::max(best, incident[j]);
                }
            }
            if (best > Real{0}) t.rho[k] = best;
        }
        for (const auto& d : nominals_) {
            if (d.node && d.through > Real{0}) {
                t.rho[static_cast<std::size_t>(node_id_of(d.name))] = d.through;
            }
        }
        for (Index b = 0; b < graph_.num_branches(); ++b) {
            const Index col = state_column_(b);
            if (col < 0 || static_cast<std::size_t>(col) >= n) continue;
            const auto& br = graph_.branch(b);
            Real r = Real{0};
            for (const Index p : {br.from, br.to}) {
                if (p != topology::Graph::ground()) r = std::max(r, t.nu[static_cast<std::size_t>(p)]);
            }
            t.rho[static_cast<std::size_t>(col)] = r > Real{0} ? r : Real{1};
        }
        return t;
    }

private:
    /// The state column of branch `b` (inductor / source / branch-form
    /// switch current), or -1: what a device nominal attaches to.
    [[nodiscard]] Index state_column_(Index b) const {
        if (pool_.is_inductor(b)) return pool_.branch_var_id_for_inductor(b, graph_);
        if (pool_.is_voltage_source(b)) return pool_.branch_var_id_for_source(b, graph_);
        return pool_.branch_var_id_for_switch(b, graph_);
    }
    /// The canonical target of a nominal spelling: `"out"`, `"L1"`,
    /// `"v(out)"`, `"i(L1)"`.
    [[nodiscard]] Nominal nominal_target_(std::string_view name,
                                           std::string_view who = "set_nominal") const {
        std::string_view key = name;
        char want = 0;
        if (name.size() > 3 && name.back() == ')' && (name.starts_with("v(") || name.starts_with("i("))) {
            want = name[0];
            key = name.substr(2, name.size() - 3);
        }
        std::optional<Index> n, b;
        if (want != 'i') {
            if (is_ground_alias_(key)) {
                throw NetlistError("", std::string{key}, std::format(
                    "{}(\"{}\"): ground is the reference and takes no nominal", who, name));
            }
            try { n = node_id_of(key); } catch (const std::out_of_range&) {}
        }
        if (want != 'v') {
            try { b = branch_id_of(key); } catch (const std::out_of_range&) {}
        }
        if (n && *n == topology::Graph::ground()) {   // an alias of ground
            throw NetlistError("", std::string{key}, std::format(
                "{}(\"{}\"): ground is the reference and takes no nominal", who, name));
        }
        if (n && b) {
            throw NetlistError(std::string{key}, std::string{key}, std::format(
                "{1}(\"{0}\"): \"{0}\" is both a node and a device; spell "
                "\"v({0})\" or \"i({0})\"", key, who));
        }
        if (n) return Nominal{graph_.node(*n).name, true};
        if (b) return Nominal{std::string{name_of(*b)}, false};
        throw NetlistError(want == 'v' ? "" : std::string{key}, want == 'v' ? std::string{key} : "",
                           std::format("{}(\"{}\"): no node or device of this circuit "
                                       "is named \"{}\"", who, name, key));
    }

    /// The composite builders' body / freewheeling-diode drop.
    CircuitBuilder& add_gated_(std::string_view fn, std::string_view name,
                               std::string_view a, std::string_view k,
                               Real R_on, Real R_off, Real V_f, Real V_th,
                               models::SwitchedDiode::Gate gate, Real I_H) {
        require_conductances_(fn, name, Real{1} / R_on, Real{1} / R_off,
                              "R_on", "R_off", R_on, R_off);
        if (!(V_f >= Real{0}) || !std::isfinite(V_f)) {
            throw std::invalid_argument(std::format(
                "{}(\"{}\"): the forward drop {} = {} must be a finite "
                "number >= 0 V.", fn, name,
                fn == "add_igbt" ? "V_ce0" : "V_f", V_f));
        }
        if (!(I_H >= Real{0}) || !std::isfinite(I_H)) {
            throw std::invalid_argument(std::format(
                "{}(\"{}\"): the holding current I_H = {} must be a finite "
                "number >= 0 A.", fn, name, I_H));
        }
        if (!(V_th >= Real{0}) || !std::isfinite(V_th)) {
            // V_th < 0 with V_f = 0 turns on at a reverse voltage and off
            // at once: guaranteed chatter.
            throw std::invalid_argument(std::format(
                "{}(\"{}\"): the turn-on threshold V_th = {} must be a "
                "finite number >= 0 V.", fn, name, V_th));
        }
        const Index a_idx = resolve_node_(a);
        const Index k_idx = resolve_node_(k);
        const Index b_id = add_branch_(name, a_idx, k_idx,
                                       topology::BranchKind::Switch);
        pool_.add_gated_diode(b_id, Real{1} / R_on, Real{1} / R_off, V_th,
                              V_f, gate, I_H);
        return *this;
    }

    /// `form=` of every helper that builds a PWL switch or diode
    /// (add-branch-form-ideal-switch D6): true for 'branch'.
    static bool is_branch_form_(std::string_view fn, std::string_view name,
                                std::string_view form) {
        if (form == "branch") return true;
        if (form == "conductance") return false;
        throw std::invalid_argument(std::format(
            "{}(\"{}\"): form='{}'; expected 'conductance' or 'branch'.", fn,
            name, form));
    }

    /// form='branch' names the helper's PWL diode: without one it would be
    /// silently ignored, so it is refused.
    static void require_form_target_(std::string_view fn, std::string_view name,
                                     bool branch, bool has_diode,
                                     std::string_view flag) {
        if (branch && !has_diode) {
            throw std::invalid_argument(std::format(
                "{}(\"{}\"): form='branch' applies to the PWL diode, but {}=false "
                "builds none; drop form= or set {}=true.", fn, name, flag, flag));
        }
    }

    // `field` is the caller's own keyword (add_diode's is V_f, the helpers' V_F).
    static void require_diode_drop_(std::string_view fn,
                                    std::string_view name, Real V_F,
                                    std::string_view field = "V_F") {
        if (!(V_F >= Real{0}) || !std::isfinite(V_F)) {
            throw std::invalid_argument(std::format(
                "{}(\"{}\"): diode conduction drop {} must be a finite "
                "number >= 0 V (got {}).", fn, name, field, V_F));
        }
    }

    // add-branch-form-ideal-switch task 2.1: the conductance form needs a
    // finite g_on > 0 (an infinite one aborted "numerically singular"
    // mid-run) and a finite g_off >= 0. `field_on`/`field_off` name the
    // caller's own parameters (R_on for a MOSFET, g_on for add_switch).
    static void require_conductances_(std::string_view fn,
                                      std::string_view name, Real g_on,
                                      Real g_off,
                                      std::string_view field_on = "g_on",
                                      std::string_view field_off = "g_off",
                                      Real shown_on = std::nan(""),
                                      Real shown_off = std::nan("")) {
        if (!(g_on > Real{0}) || !std::isfinite(g_on)) {
            throw std::invalid_argument(std::format(
                "{}(\"{}\"): {} = {} is invalid: the conductance form needs a "
                "finite on-conductance g_on > 0 (an ideal R_on = 0 switch is "
                "the branch form, add_ideal_switch).", fn, name, field_on,
                std::isnan(shown_on) ? g_on : shown_on));
        }
        if (!(g_off >= Real{0}) || !std::isfinite(g_off)) {
            throw std::invalid_argument(std::format(
                "{}(\"{}\"): {} = {} is invalid: the off-conductance g_off "
                "must be finite and >= 0.", fn, name, field_off,
                std::isnan(shown_off) ? g_off : shown_off));
        }
    }

    /// Smallest nonzero branch-form R_on (Ohm): DECISIONS #41.
    static constexpr Real kBranchRonMin = Real{1e-9};

    static void require_branch_values_(std::string_view fn,
                                       std::string_view name, Real R_on,
                                       Real g_off) {
        if (!(R_on >= Real{0}) || !std::isfinite(R_on)) {
            throw std::invalid_argument(std::format(
                "{}(\"{}\"): R_on = {} is invalid: the branch form needs a "
                "finite R_on >= 0 (0 is the ideal switch).", fn, name, R_on));
        }
        // 0 is decided exactly everywhere (structure, port coordinates); an
        // R_on below kBranchRonMin is neither: its ON port row 1/R_on is
        // past any circuit's conductance scale (add-branch-form-ideal-switch
        // DECISIONS #41).
        if (R_on > Real{0} && R_on < kBranchRonMin) {
            throw std::invalid_argument(std::format(
                "{}(\"{}\"): R_on = {} is invalid: a branch-form R_on below {} "
                "Ohm is past the round-off resolution of the port. Give R_on = 0 "
                "for the ideal switch, or R_on >= {} Ohm.", fn, name, R_on,
                kBranchRonMin, kBranchRonMin));
        }
        if (!(g_off >= Real{0}) || !std::isfinite(g_off)) {
            throw std::invalid_argument(std::format(
                "{}(\"{}\"): g_off = {} is invalid: the off-conductance must "
                "be finite and >= 0 (0 is the ideal open switch).", fn, name,
                g_off));
        }
    }

    // The conductance a branch-form switch reports as g_on (never stamped).
    [[nodiscard]] static Real branch_g_on_(Real R_on) noexcept {
        return R_on > Real{0} ? Real{1} / R_on
                              : std::numeric_limits<Real>::infinity();
    }

    [[nodiscard]] static constexpr bool is_ground_alias_(
        std::string_view name) noexcept {
        return name == "gnd" || name == "GND" || name == "0";
    }

    /// Human-readable BranchKind label — used in error messages
    /// (`switch_index_of` rejection) and in `devices()[i].kind`.
    /// Matches the lowercase enum-name convention the GUI expects.
    [[nodiscard]] static constexpr std::string_view branch_kind_name_(
        topology::BranchKind k) noexcept {
        switch (k) {
            case topology::BranchKind::PassiveLinear: return "passive";
            case topology::BranchKind::Source:        return "source";
            case topology::BranchKind::Switch:        return "switch";
            case topology::BranchKind::Nonlinear:     return "nonlinear";
        }
        return "unknown";
    }

    /// Node name lookup that handles the ground sentinel (-1) by
    /// returning "gnd". Used by `devices()` to build the terminals
    /// list. The graph stores user-supplied names in `Node::name`.
    [[nodiscard]] std::string node_name_or_ground_(Index id) const {
        if (id == topology::Graph::ground()) return "gnd";
        if (id < 0 || id >= graph_.num_nodes()) return "";
        return graph_.node(id).name;
    }

    Index resolve_node_(std::string_view name) {
        if (is_ground_alias_(name)) {
            return graph_.ground();
        }
        // Heterogeneous find — no allocation when the node was
        // already registered (the common case for nets touched
        // by multiple devices).
        const auto it = node_map_.find(name);
        if (it != node_map_.end()) {
            return it->second;
        }
        // First insertion: materialise the owned string once.
        std::string owned{name};
        const Index idx = graph_.add_node(owned);
        node_map_.emplace(std::move(owned), idx);
        return idx;
    }

    /// Transparent hash + equal so `node_map_.find(string_view)`
    /// works without materialising a `std::string` per lookup.
    struct NodeKeyHash {
        using is_transparent = void;
        std::size_t operator()(std::string_view sv) const noexcept {
            return std::hash<std::string_view>{}(sv);
        }
        std::size_t operator()(const std::string& s) const noexcept {
            return std::hash<std::string_view>{}(s);
        }
        std::size_t operator()(const char* c) const noexcept {
            return std::hash<std::string_view>{}(c);
        }
    };

    /// Helper used by every `add_*` method: forwards to
    /// `graph_.add_branch`, then registers the user-supplied
    /// component name (if any) keyed on the new branch id.
    ///
    /// v2.0 Phase 1: the name is ALSO pushed into the Graph itself
    /// (audit finding `kernel-has-no-name-context-for-errors`).
    /// Before, names lived only here and never crossed into the
    /// kernel, so every solver diagnostic could speak only in
    /// integer ids and mask bitstrings; now a singular factorization
    /// or a stalled Newton can name the offending device.
    // add-controlled-source-set helpers.
    void mark_flux_(std::string_view node) {
        const Index idx = resolve_node_(node);
        if (idx != graph_.ground()) pool_.mark_flux_node(idx);
    }
    static void require_geometry_(std::string_view method, std::string_view name,
                                  Real area, Real length) {
        if (!(area > Real{0}) || !std::isfinite(area)) {
            throw std::invalid_argument(std::format(
                "{}(\"{}\"): area must be positive and finite (got {}).",
                method, name, area));
        }
        if (!(length > Real{0}) || !std::isfinite(length)) {
            throw std::invalid_argument(std::format(
                "{}(\"{}\"): length must be positive and finite (got {}).",
                method, name, length));
        }
    }
    static void require_finite_(std::string_view method,
                                std::string_view name, std::string_view key,
                                Real v) {
        if (!std::isfinite(v)) {
            throw std::invalid_argument(std::format(
                "{}(\"{}\"): {} must be finite (got {})", method, name,
                key, v));
        }
    }

    /// The branch a CCCS / CCVS senses: it must exist and carry a
    /// current unknown.
    [[nodiscard]] Index sensed_branch_(std::string_view method,
                                       std::string_view name,
                                       std::string_view control) const {
        const auto hit = branch_index_.find(control);
        if (hit == branch_index_.end() ||
            !(pool_.is_voltage_source(hit->second) ||
              pool_.is_inductor(hit->second))) {
            throw std::invalid_argument(std::format(
                "{}(\"{}\"): control \"{}\" {}; sense through a 0 V "
                "voltage source (any voltage-source kind), an inductor, a "
                "VCVS, a CCVS or an ideal-transformer secondary, added "
                "before \"{}\"", method, name, control,
                hit == branch_index_.end()
                    ? "names no branch added so far"
                    : "carries no current unknown",
                name));
        }
        return hit->second;
    }

    Index add_branch_(std::string_view component_name,
                      Index from, Index to,
                      topology::BranchKind kind) {
        // v2.0 (audit A.7): a DUPLICATE component name is an
        // error, not a shrug. It used to be accepted silently and
        // `branch_id_of` returned the FIRST match, so the second
        // device was unreachable by name for the rest of the run —
        // no error, no warning, and every name-based accessor,
        // trace and diagnostic pointed at the wrong branch.
        // Subsystem instancing makes this urgent: one typo'd path
        // would collide a hundred devices in silence.
        if (!component_name.empty()) {
            const auto dup = branch_index_.find(component_name);
            if (dup != branch_index_.end()) {
                throw std::invalid_argument(std::format(
                        "CircuitBuilder: component name \"{}\" is "
                        "already used by branch {}. Names must be "
                        "unique — `branch_id_of` and every "
                        "name-based accessor, trace and diagnostic "
                        "resolve by name, so a second device with "
                        "this one would be unreachable and the "
                        "first would answer for it. (Building "
                        "repeated cells? `define_subsystem` scopes "
                        "names for you: leg_a/sm17/D2.)",
                        component_name, dup->second));
            }
        }
        const Index b_id = graph_.add_branch(from, to, kind);
        if (!component_name.empty()) {
            branch_names_.emplace(b_id, std::string{component_name});
            branch_index_.emplace(std::string{component_name}, b_id);
            graph_.set_branch_name(b_id, std::string{component_name});
        }
        return b_id;
    }

    CircuitBuilder(const CircuitBuilder&) = default;
    CircuitBuilder& operator=(const CircuitBuilder&) = default;

    friend class ir::Circuit;  // with_value: set_value_ with its own name
    friend struct ir::YamlIo;  // from_yaml replays branches and the pool

    struct FieldRef_ {
        Index branch;
        std::uint16_t field;
        const ir::FieldSpec* spec;
    };

    /// Resolve "<device>.<field>"; refuses, naming device and field, an
    /// unknown device or field and a power-MOSFET composite member.
    [[nodiscard]] FieldRef_ resolve_field_(std::string_view fn,
                                           std::string_view device_dot_field) const {
        const auto dot = device_dot_field.rfind('.');
        if (dot == std::string_view::npos || dot == 0 ||
            dot + 1 == device_dot_field.size()) {
            throw std::invalid_argument(std::format(
                "{}(\"{}\"): expected \"<device>.<field>\", e.g. "
                "\"R1.R\"", fn, device_dot_field));
        }
        const auto dev = device_dot_field.substr(0, dot);
        const auto field = device_dot_field.substr(dot + 1);
        const auto hit = branch_index_.find(dev);
        if (hit == branch_index_.end()) {
            throw std::invalid_argument(std::format(
                "{}(\"{}\"): no device named \"{}\"",
                fn, device_dot_field, dev));
        }
        const Index b = hit->second;
        for (const auto& [ch, rec] : power_mosfets_) {
            const bool member = ch == b ||
                std::find(rec.sub_elements.begin(), rec.sub_elements.end(),
                          dev) != rec.sub_elements.end();
            if (member) {
                throw std::invalid_argument(std::format(
                    "{}(\"{}\"): \"{}\" belongs to the power MOSFET "
                    "\"{}\", whose element values are derived from its "
                    "datasheet record; rebuild it with the new value",
                    fn, device_dot_field, dev, rec.name));
            }
        }
        const auto kind = pool_.kind_of(b);
        const auto* spec = ir::find_field(kind, field);
        if (spec == nullptr) {
            std::string names;
            for (const auto& f : ir::fields_of(kind)) {
                names += names.empty() ? "" : ", ";
                names += f.name;
            }
            throw std::invalid_argument(std::format(
                "{}(\"{}\"): device \"{}\" ({}) has no value field "
                "\"{}\"; its fields: {}", fn, device_dot_field, dev,
                pwl::kKindCaps[static_cast<std::size_t>(kind)].name, field,
                names.empty() ? std::string{"none"} : names));
        }
        return FieldRef_{b, static_cast<std::uint16_t>(
                             spec - ir::fields_of(kind).data()), spec};
    }

    /// Write one field after checking the device as its `add_*` does
    /// (`ir::check_device`); a refusal leaves the device unchanged.
    void apply_field_(const FieldRef_& r, Real value,
                      std::string_view fn = {}, std::string_view what = {}) {
        auto params = pool_.params_of(r.branch);
        r.spec->set(params, value);
        try {
            ir::check_device(params, r.spec->name);
        } catch (const std::invalid_argument& e) {
            throw std::invalid_argument(std::format(
                "{}(\"{}\"): device \"{}\": {} (got {} = {})", fn, what,
                graph_.branch_name(r.branch), e.what(), r.spec->name, value));
        }
        pool_.params_of_mut(r.branch) = std::move(params);
        pool_.sync_derived_values(r.branch);
    }

    /// A branch-form switch or diode (add-branch-form-ideal-switch) is
    /// stamped from its R_on (kept beside the pool's g_on) and g_off, both
    /// allowed to be 0; its V_th / V_f go through the field table. g_on
    /// and R_off are not read by the branch law: refused by name, as
    /// `check_device` refuses an unread field. Returns false when
    /// `device_dot_field` is not a branch-form R_on / g_off / g_on / R_off.
    /// `I_H` of a gated PWL device (add-pwl-igbt-and-thyristor): a value
    /// of the gated law only, so not a row of the diode's field table
    /// (every plain diode would emit and hash it).
    bool set_holding_current_(std::string_view fn,
                              std::string_view device_dot_field, Real value) {
        const auto dot = device_dot_field.rfind('.');
        if (dot == std::string_view::npos ||
            device_dot_field.substr(dot + 1) != "I_H") {
            return false;
        }
        const auto dev = device_dot_field.substr(0, dot);
        const auto hit = branch_index_.find(dev);
        if (hit == branch_index_.end()) return false;
        auto params = pool_.params_of(hit->second);
        auto* sd = std::get_if<models::SwitchedDiode::Params>(&params);
        if (sd == nullptr || sd->gate == models::SwitchedDiode::Gate::None) {
            return false;
        }
        if (!(std::isfinite(value) && value >= Real{0})) {
            throw std::invalid_argument(std::format(
                "{}(\"{}\"): I_H of device \"{}\" must be a finite number "
                ">= 0 (got {})", fn, device_dot_field, dev, value));
        }
        sd->I_H = value;
        pool_.params_of_mut(hit->second) = std::move(params);
        pool_.sync_derived_values(hit->second);
        return true;
    }

    /// A branch-form switch / diode's g_on or g_off field (bindable: a
    /// parameter's g_on drives R_on = 1/g_on).
    [[nodiscard]] bool branch_rate_field_(const FieldRef_& r) const {
        return pool_.is_branch_form(r.branch) &&
               (r.spec->name == "g_on" || r.spec->name == "g_off");
    }

    /// Write a parameter's value to a branch-form g_on (R_on = 1/g_on, an
    /// infinite g_on is R_on = 0) or g_off on `params`, checked as the
    /// branch form's builder checks it; `R_on` is the device's, updated.
    void set_branch_rate_(std::string_view fn, std::string_view what,
                          pwl::DevicePool::ParamsVariant& params,
                          const FieldRef_& r, Real value, Real& R_on) const {
        Real* g_on = nullptr;
        Real* g_off = nullptr;
        std::visit([&](auto& prm) {
            if constexpr (requires { prm.g_on; prm.g_off; }) {
                g_on = &prm.g_on;
                g_off = &prm.g_off;
            }
        }, params);
        const auto dev = graph_.branch_name(r.branch);
        if (r.spec->name == "g_on") {
            if (!(value > Real{0})) {
                throw std::invalid_argument(std::format(
                    "{}(\"{}\"): g_on of branch-form device \"{}\" must be "
                    "> 0 (it sets R_on = 1/g_on), got {}", fn, what, dev, value));
            }
            // a parameter is finite (a document never holds an infinity), so
            // the ideal limit R_on = 0 is set as set_value("<dev>.R_on", 0)
            R_on = Real{1} / value;
        } else {
            *g_off = value;
        }
        require_branch_values_(fn, dev, R_on, *g_off);
        *g_on = branch_g_on_(R_on);
    }

    bool set_branch_form_value_(std::string_view fn,
                                std::string_view device_dot_field, Real value) {
        const auto dot = device_dot_field.rfind('.');
        if (dot == std::string_view::npos) return false;
        const auto dev = device_dot_field.substr(0, dot);
        const auto field = device_dot_field.substr(dot + 1);
        const auto hit = branch_index_.find(dev);
        if (hit == branch_index_.end() || !pool_.is_branch_form(hit->second) ||
            field == "V_th" || field == "V_f") {
            return false;
        }
        const Index b = hit->second;
        auto params = pool_.params_of(b);
        Real* g_on = nullptr;
        Real* g_off = nullptr;
        bool diode = false;
        std::visit([&](auto& prm) {
            if constexpr (requires { prm.g_on; prm.g_off; }) {
                g_on = &prm.g_on;
                g_off = &prm.g_off;
                diode = requires { prm.V_f; };
            }
        }, params);
        if (g_on == nullptr) return false;
        Real R_on = pool_.branch_R_on(b);
        if (field == "R_on") {
            R_on = value;
        } else if (field == "g_off") {
            *g_off = value;
        } else {
            throw std::invalid_argument(std::format(
                "{}(\"{}\"): device \"{}\" is in branch form: its fields "
                "are R_on, g_off{} (the branch law does not read {})", fn,
                device_dot_field, dev, diode ? ", V_th, V_f" : "", field));
        }
        require_branch_values_(fn, dev, R_on, *g_off);
        *g_on = branch_g_on_(R_on);
        pool_.params_of_mut(b) = std::move(params);
        pool_.set_branch_form(b, R_on);
        // a set value wins over a binding of the field it moves (R_on is g_on's)
        if (const auto* sp = ir::find_field(pool_.kind_of(b),
                                            field == "R_on" ? "g_on" : "g_off")) {
            unbind_(b, static_cast<std::uint16_t>(sp - ir::fields_of(pool_.kind_of(b)).data()));
        }
        return true;
    }

    void set_value_(std::string_view fn, std::string_view device_dot_field,
                    Real value) {
        if (set_branch_form_value_(fn, device_dot_field, value)) return;
        if (set_holding_current_(fn, device_dot_field, value)) return;
        const auto r = resolve_field_(fn, device_dot_field);
        if (!ir::within(r.spec->bound, value)) {
            throw std::invalid_argument(std::format(
                "{}(\"{}\"): field {} of device \"{}\" must be {} "
                "(got {})", fn, device_dot_field, r.spec->name,
                graph_.branch_name(r.branch), ir::bound_text(r.spec->bound),
                value));
        }
        apply_field_(r, value, fn, device_dot_field);
        unbind_(r.branch, r.field);
    }

    void unbind_(Index branch, std::uint16_t field) {
        std::erase_if(bindings_, [&](const ParamBinding& x) {
            return x.branch == branch && x.field == field;
        });
    }

    /// The stored (flattened) name of a parameter `local` declared in
    /// the open scope; refuses an empty name, '.', a '/' inside a scope
    /// and a name already declared there.
    [[nodiscard]] std::string declare_name_(std::string_view who, std::string_view local) const {
        if (local.empty() || local.find('.') != std::string_view::npos ||
            (cur_scope_ != 0 && local.find('/') != std::string_view::npos)) {
            throw std::invalid_argument(std::format(
                "{}: a parameter name must be non-empty and contain no '.'{}", who,
                cur_scope_ != 0 ? " (and, inside a scope, no '/')" : ""));
        }
        auto full = scoped_name(local);
        if (full.find('.') != std::string::npos) {
            throw std::invalid_argument(std::format(
                "{}: scope \"{}\" contains a '.', so a parameter cannot be "
                "declared in it (\"{}\" would read as device.field)", who,
                scope_path(cur_scope_), full));
        }
        if (find_param_(full) != kNoParam_) {
            throw std::invalid_argument(std::format(
                "{}: a parameter of that name already exists{}", who,
                cur_scope_ != 0 ? std::format(" in scope \"{}\"", scope_path(cur_scope_))
                                : std::string{}));
        }
        return full;
    }

    static constexpr std::size_t kNoParam_ = static_cast<std::size_t>(-1);
    [[nodiscard]] std::size_t find_param_(std::string_view name) const noexcept {
        for (std::size_t i = 0; i < params_.size(); ++i) {
            if (params_[i].name == name) return i;
        }
        return kNoParam_;
    }
    [[nodiscard]] std::size_t require_param_(std::string_view fn,
                                             std::string_view name) const {
        // lexical first (an open scope's own name, then outward), then the full name
        const auto l = lookup_param(name);
        const auto i = l ? std::size_t{*l} : find_param_(name);
        if (i == kNoParam_) {
            std::string names;
            for (const auto& p : params_) {
                names += names.empty() ? "" : ", ";
                names += p.name;
            }
            throw std::invalid_argument(std::format(
                "{}: no parameter named \"{}\"; parameters: {}", fn, name,
                names.empty() ? std::string{"none"} : names));
        }
        return i;
    }
    // An infinite bound is no bound (stored as none, so a document never
    // holds an infinity); a NaN bound is refused.
    static std::optional<Real> param_bound_(std::string_view name, std::string_view which,
                                            std::optional<Real> v) {
        if (!v) return v;
        if (std::isnan(*v)) {
            throw std::invalid_argument(std::format(
                "param(\"{}\"): {} must be a number or none (got nan)", name, which));
        }
        return std::isinf(*v) ? std::nullopt : v;
    }

    static void check_param_(const ir::Parameter& p, Real value) {
        if (!std::isfinite(value) || (p.lo && value < *p.lo) ||
            (p.hi && value > *p.hi)) {
            throw std::invalid_argument(std::format(
                "parameter \"{}\" must be a finite number{}{} (got {})",
                p.name,
                p.lo ? std::format(" >= {}", *p.lo) : std::string{},
                p.hi ? std::format(" <= {}", *p.hi) : std::string{}, value));
        }
    }

    std::vector<ir::Parameter> params_;
    std::vector<ir::Expr>      exprs_;     // parallel to params_ (empty: literal)
    std::vector<ParamBinding>  bindings_;
    // group 9: domains declared with node(name, domain).
    std::unordered_map<Index, ir::Domain> node_domains_;
    // group 8: the scope tree (id i > 0 is scopes_[i - 1]), its index by
    // path, the open scope and the scopes to return to.
    std::vector<ir::Scope>     scopes_;
    std::unordered_map<std::string, std::uint32_t,
                        NodeKeyHash, std::equal_to<>> scope_index_;
    std::uint32_t              cur_scope_ = 0;
    std::vector<std::uint32_t> scope_stack_;

    /// The builder's graph, copyable only through `Graph::clone` so
    /// the builder's (private) copy constructor stays a default one:
    /// a member added later is copied without anyone listing it.
    struct GraphSlot_ : topology::Graph {
        GraphSlot_() = default;
        GraphSlot_(const GraphSlot_& o) : topology::Graph(o.clone()) {}
        GraphSlot_& operator=(const GraphSlot_& o) {
            static_cast<topology::Graph&>(*this) = o.clone();
            return *this;
        }
        GraphSlot_(GraphSlot_&&) noexcept = default;
        GraphSlot_& operator=(GraphSlot_&&) noexcept = default;
    };

    GraphSlot_                              graph_;
    pwl::DevicePool                         pool_;
    std::unordered_map<std::string, Index,
                        NodeKeyHash, std::equal_to<>> node_map_;
    numeric::Dictionary<Index, std::string> branch_names_;
    /// name -> branch id. Serves BOTH the duplicate check and
    /// `branch_id_of`, which was an O(num_branches) linear scan:
    /// building a 400-cell design was quadratic in the name
    /// lookups alone (measured 8.6 ms for 2401 branches with a
    /// scan-based duplicate check, growing 7x for 4x the cells).
    std::unordered_map<std::string, Index,
                        NodeKeyHash, std::equal_to<>> branch_index_;
    // add-python-builder-ergonomics: per-branch IC storage, consumed
    // by `initial_state()`. Keyed by branch_id so `set_initial` and
    // the IC-aware overloads of add_capacitor / add_inductor share
    // the same backing dict.
    std::unordered_map<Index, Real>         initial_conditions_;
    // Alias storage. Mutable through `set_alias`; consulted by the
    // canonical lookups (`node_id_of`, `branch_id_of`).
    std::unordered_map<std::string, AliasTarget> aliases_;
    std::vector<std::string> probes_;   // declared probes (7.4)
    std::vector<Nominal> nominals_;     // add-variable-nominal-and-units 2.1
    // add-power-mosfet-datasheet-device: channel branch id -> composite.
    std::unordered_map<Index, models::PowerMosfet::Record> power_mosfets_;
    std::vector<CompositeRecord> composites_;
    // add-immutable-circuit-ir group 3: opaque control declarations.
    std::vector<ir::ControlDecl> controls_;
    // add-schematic-renderer-v2: per-component placement hints.
    std::unordered_map<std::string, PositionHint> position_hints_;
};

}  // namespace pulsim::builder

// `CircuitBuilder::build()` is defined with `ir::Circuit`.
#include "pulsim/ir/circuit.hpp"
