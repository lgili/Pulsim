#pragma once

// add-kernel-simulation-object: the run options and THE option x engine
// table.
//
// `kRunOptionTable` is the one declaration of every option a run takes
// (the keywords of `pulsim.simulate()`): which engines honour it, which
// value means "not requested", and the mechanism the others lack. The
// capability check (`option_refusals`), the routing of engine='auto'
// (`fixed_only`) and the Python surface (`pulsim.option_capabilities()`,
// simulate()'s refusals) all read it, so an option cannot be honoured on
// one engine and silently ignored on another: an engine outside its
// `engines` refuses it by name.
//
// `Defaults` is the one table of default values. `RunOptions` leaves
// every engine-dependent value as an empty optional ("not set" is never
// a sentinel); `to_simulation_options` / `to_trbdf2_options` resolve it
// for today's two drivers, exactly as simulate() did.

#include "pulsim/numeric/types.hpp"
#include "pulsim/pwl/device_pool.hpp"
#include "pulsim/sim/defaults.hpp"
#include "pulsim/solver/options.hpp"
#include "pulsim/solver/trbdf2_transient.hpp"
#include "pulsim/solver/unsupported.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace pulsim::sim {

using pwl::Engine;

/// The engines a run can land on, as table bits.
inline constexpr std::uint8_t kPwl = pwl::engine_bit(Engine::FixedTrap);
inline constexpr std::uint8_t kTrBdf2 = pwl::engine_bit(Engine::TrBdf2);
inline constexpr std::uint8_t kExact = pwl::engine_bit(Engine::Dsed);
inline constexpr std::uint8_t kEvery = kPwl | kTrBdf2 | kExact;
inline constexpr std::array<Engine, 3> kRunEngines{
    Engine::FixedTrap, Engine::TrBdf2, Engine::Dsed};

/// Which value of an option means "not requested" (so no engine is asked
/// to honour it). `Always`: every engine honours every value.
enum class Unset : std::uint8_t {
    Always,      // honoured everywhere; no value is a request to refuse
    None,        // None / nullopt
    Falsy,       // None, False, 0, empty
    NoneOrOne,   // store_every: 1 records every step
    NoneOrZero,  // max_dt_halvings: 0 asks for no retry, which no engine lacks
    Legacy,      // mode_selection / device_path: None / 'legacy' is the default
    Integrator,  // None; on pwl also 'kernel' / 'default' (its own integrator)
};

struct OptionSpec {
    std::string_view name;     // the simulate() keyword
    std::uint8_t engines;      // the engines that honour it
    Unset unset;
    std::string_view default_text;  // documented default (resolved: Defaults)
    std::string_view why;      // the mechanism the other engines lack
    [[nodiscard]] constexpr bool honoured_by(Engine e) const noexcept {
        return (engines & pwl::engine_bit(e)) != 0;
    }
};

/// The option x engine table. Order = simulate()'s signature order (it is
/// the order refusals are listed in). Python reads it through
/// `pulsim._pulsim.run_option_table()`; a test asserts its names equal
/// simulate()'s parameters.
inline constexpr std::array<OptionSpec, 57> kRunOptionTable{{
    // 'auto': with dt pwl; without dt trbdf2 (the exact route stays opt-in:
    // engine='dsed'; owner decision 2026-12-02).
    {"engine", kEvery, Unset::Always, "'auto'", ""},
    {"rtol", kTrBdf2 | kExact, Unset::None, "1e-5 (trbdf2), 1e-6 (exact)",
     "rtol bounds a variable step's error estimate; a fixed step has none"},
    {"atol", kTrBdf2 | kExact, Unset::None, "1e-8 (trbdf2), 1e-9 (exact)",
     "atol bounds a variable step's error estimate; a fixed step has none"},
    {"dt_init", kTrBdf2 | kExact, Unset::None,
     "kernel's choice (trbdf2), 1e-9 (exact)",
     "dt_init is a variable-step controller's first step"},
    // 'esdirk43' on trbdf2 (add-high-order-stiff-integrator); the exact
    // engine's names there and 'esdirk43' on the exact engine are refused by
    // simulate() by value.
    {"integrator", kTrBdf2 | kExact, Unset::Integrator,
     "'auto' (exact), TR-BDF2 (trbdf2)",
     "integrator selects a variable-step integrator; a fixed step has its own"},
    {"stiffness_threshold", kExact, Unset::None, "10.0",
     "stiffness_threshold tunes the exact engine's RK45/BDF2 dispatch"},
    {"h_bdf2", kExact, Unset::None, "1e-6",
     "h_bdf2 is the exact engine's BDF2 segment step"},
    {"t_start", kEvery, Unset::Always, "0.0", ""},
    {"switch_fn", kEvery, Unset::Always, "None", ""},
    {"b_extra_fn", kEvery, Unset::Always, "None", ""},
    // Controllers run on every engine (the exact engine ticks them on its
    // event queue). An every-step step_observer on a variable-step engine
    // is refused by its own message (it needs a controller_period).
    {"step_observer", kEvery, Unset::Always, "None", ""},
    {"start_from_dc_op", kPwl, Unset::Falsy, "False",
     "start_from_dc_op is a fixed-step entry point"},
    {"enable_nonlinear_refresh", kPwl | kTrBdf2, Unset::None,
     "None (stamp the Newton devices when there are any)",
     "enable_nonlinear_refresh governs a Newton solve the exact engine does "
     "not run"},
    {"max_newton_iterations", kPwl | kTrBdf2, Unset::None, "50",
     "max_newton_iterations bounds a Newton solve the exact engine does not "
     "run"},
    {"max_event_iterations", kPwl | kTrBdf2, Unset::None, "16",
     "max_event_iterations bounds a diode event iteration the exact engine "
     "does not run"},
    {"strict_event_iterations", kPwl, Unset::Falsy, "False",
     "strict_event_iterations belongs to the fixed-step diode iteration"},
    // refactor-unified-transient-stepper 9.2: the reasons of design D5
    {"max_dt_halvings", kPwl, Unset::NoneOrZero, "6",
     "max_dt_halvings is the fixed step's halving ladder; the LTE "
     "controller already retries with a smaller step"},
    {"voltage_sanity_factor", kEvery, Unset::Always, "100", ""},
    // trbdf2: Decimate{n} on the accepted grid (every n-th row, every
    // mode change's two rows; solver::decimate_accepted).
    {"store_every", kPwl | kTrBdf2, Unset::NoneOrOne, "1",
     "store_every decimates a uniform grid"},
    {"auto_regularize", kEvery, Unset::Always, "True", ""},
    {"tol_newton_dx", kPwl | kTrBdf2, Unset::None, "1e-9",
     "tol_newton_dx bounds a Newton solve the exact engine does not run"},
    {"tol_newton_res", kPwl | kTrBdf2, Unset::None, "1e-9",
     "tol_newton_res bounds a Newton solve the exact engine does not run"},
    {"enable_newton_line_search", kPwl | kTrBdf2, Unset::Falsy, "False",
     "enable_newton_line_search changes a Newton solve the exact engine "
     "does not run"},
    {"enable_newton_lm", kPwl | kTrBdf2, Unset::Falsy, "False",
     "enable_newton_lm changes a Newton solve the exact engine does not run"},
    {"newton_roundoff_budget", kPwl | kTrBdf2, Unset::None, "130",
     "newton_roundoff_budget bounds a Newton roundoff acceptance the exact "
     "engine does not make"},
    {"enable_substep_state_correction", kPwl, Unset::Falsy,
     "None (pwl: follows discontinuity_restart)",
     "enable_substep_state_correction is the fixed-step commutation split; "
     "events are localised here"},
    {"discontinuity_restart", kPwl, Unset::Falsy,
     "None (pwl: True; not under mmc_arms)",
     "discontinuity_restart is the fixed-step engine's restart rule"},
    {"split_snap", kPwl, Unset::None, "1e-6 (2.1.0: 0.01)",
     "split_snap is the fixed-step event split's snap band"},
    {"resolution_diagnostics", kPwl, Unset::Falsy, "False",
     "resolution_diagnostics estimates a fixed step's truncation"},
    {"on_impulse", kEvery, Unset::Always, "'record'", ""},
    {"inductor_freeze_di_max", kPwl, Unset::None, "None (off)",
     "inductor_freeze_di_max is a fixed-step post-solve guard"},
    {"inductor_abs_clamp", kPwl, Unset::None, "None (off)",
     "inductor_abs_clamp is a fixed-step post-solve guard"},
    // trbdf2: per stored row, through TrBdf2Options::row_sink (9.3)
    {"progress", kEvery, Unset::Falsy, "False", ""},
    {"initial_state", kEvery, Unset::Always, "None (the circuit's ICs)", ""},
    {"should_continue", kPwl | kTrBdf2, Unset::None, "None",
     "should_continue is a cancellation hook the exact engine does not poll"},
    {"closed_loops", kEvery, Unset::Always, "None", ""},
    // trbdf2: the stored rows, through TrBdf2Options::row_sink (9.3)
    {"live_stream", kPwl | kTrBdf2, Unset::None, "None",
     "live_stream pushes a time-stepping engine's stored rows as it runs"},
    {"mmc_arms", kPwl, Unset::Falsy, "None",
     "mmc_arms drives the fixed-step observer/b_extra pair"},
    {"on_cache", kPwl, Unset::None, "None",
     "on_cache refactors the fixed-step engine's PWL cache mid-run; the "
     "other engines have no such cache, so the hook would never fire and "
     "whatever it was closing (an electro-thermal loop, usually) would "
     "silently stay open"},
    {"controller_period", kEvery, Unset::Always, "None", ""},
    {"resume_from", kEvery, Unset::Always, "None", ""},
    {"solver", kEvery, Unset::Always, "None", ""},
    // pwl / trbdf2: the stage recurrence (add-parameter-sensitivities
    // group 5), a run that meets an event refused by name there
    {"sensitivities", kEvery, Unset::None, "None", ""},
    {"mode_selection", kEvery, Unset::Legacy, "None ('legacy')", ""},
    {"allow_implicit_segments", kExact, Unset::None, "None",
     "allow_implicit_segments governs the exact engine's numeric segments"},
    // Every engine: the policy for controlled switches nothing drives,
    // decided above the dispatch (pulsim._undriven_policy, task 11.3).
    {"undriven", kEvery, Unset::Always, "None ('refuse')", ""},
    // Every engine: a kernel recorder pass over the stored arrays, composed
    // above the dispatch (pulsim._recorders); a resume_from continues the
    // record from the snapshot's recorder state (task 0b.7).
    {"recorders", kEvery, Unset::Always, "None", ""},
    // update-number-changing-release: without dt the exact engine's samples
    // are chosen by rule (a dt, store_every or recorders keep today's samples)
    // 0 = off (the old samples): not a request, so no engine refuses it.
    {"output_rtol", kExact, Unset::Falsy, "None (1e-5 without dt; 0 = off)",
     "output_rtol is the exact engine's output-grid rule"},
    // add-exact-propagator-strategy 17.1: rows on a grid read from the exact flow
    {"dt_out", kExact, Unset::None, "None (the steps are the rows)",
     "dt_out is the exact engine's output grid, read from its exact flow"},
    // update-trbdf2-commutation-resolution: the stage-point interpolation test
    {"interp_tol", kTrBdf2, Unset::None, "1e-3 (0 = off)",
     "interp_tol tests a variable step's trapezoidal stage; a fixed step and "
     "the exact engine's segments have none"},
    // add-trbdf2-event-limits: False drops the right limits 3.2 added to trbdf2
    {"edge_limits", kTrBdf2, Unset::None, "None (False)",
     "edge_limits switches the variable-step engine's added right limits; the "
     "fixed and exact engines always store theirs"},
    // probes 6.1: the committed companion current of named capacitors
    {"record_currents", kPwl | kTrBdf2, Unset::None, "None",
     "record_currents reads the companion history of the fixed / variable-"
     "step integrator, which the exact engine does not keep"},
    {"control_tick", kEvery, Unset::Always, "'state'", ""},
    {"device_path", kPwl | kTrBdf2, Unset::Legacy, "None ('interface')",
     "device_path selects which code stamps the Newton devices; the exact "
     "engine stamps its own"},
    // simulate()'s signature also has `dt` and `t_end` (every engine; the
    // run window) — rows so the table covers every parameter.
    {"t_end", kEvery, Unset::Always, "required", ""},
    {"dt", kEvery, Unset::Always,
     "None (pwl: required; trbdf2: kernel ceiling; exact: 1e-5)", ""},
    // Not a keyword: the circuit feature the router reads (C blocks).
    {"c_blocks", kPwl | kTrBdf2, Unset::Falsy, "",
     "C blocks sample on a fixed dt grid"},
}};

[[nodiscard]] constexpr const OptionSpec* find_option(std::string_view name) noexcept {
    for (const auto& o : kRunOptionTable) {
        if (o.name == name) return &o;
    }
    return nullptr;
}

enum class EngineChoice : std::uint8_t { Auto, Pwl, TrBdf2, Exact };
enum class ModeSelection : std::uint8_t { Legacy, Shadow, Lcp };
enum class OnImpulse : std::uint8_t { Record, Warn, Error };

/// The kernel-level run options: one field per simulate() keyword the
/// kernel reads. Python-composed attachments (gate sources, observers,
/// controllers, streams) are not options; `Simulation` takes them.
struct RunOptions {
    EngineChoice engine = EngineChoice::Auto;
    Real t_start = Real{0};
    Real t_end = Real{0};
    /// pwl: the fixed step (required); trbdf2 / exact: the step ceiling.
    std::optional<Real> dt;

    // Variable step (trbdf2, exact).
    std::optional<Real> rtol, atol, dt_init;
    // Exact engine only.
    std::optional<Real> stiffness_threshold, h_bdf2;

    // Newton (pwl, trbdf2).
    std::optional<bool> enable_nonlinear_refresh;
    std::optional<Size> max_newton_iterations;
    std::optional<Real> tol_newton_dx, tol_newton_res;
    std::optional<bool> enable_newton_line_search, enable_newton_lm;
    std::optional<Size> newton_roundoff_budget;
    /// trbdf2's stage-point interpolation test (solver::TrBdf2Options).
    std::optional<Real> interp_tol;
    /// trbdf2's added right limits (solver::TrBdf2Options::edge_limits).
    std::optional<bool> edge_limits;

    // Events.
    std::optional<Size> max_event_iterations;
    bool strict_event_iterations = false;
    ModeSelection mode_selection = ModeSelection::Legacy;
    /// integrator='esdirk43' on trbdf2 (add-high-order-stiff-integrator).
    bool integrator_esdirk43 = false;
    OnImpulse on_impulse = OnImpulse::Record;
    /// A/B switch of the fixed engine's mode guard (not a user option).
    bool mode_guard = true;
    /// control_tick='state' (G30): controllers read the state at their
    /// instant; the fixed engine then snaps split edges by 1e-6 dt.
    bool control_tick_state = Defaults::control_tick_state;

    // Fixed step (pwl).
    std::optional<Size> max_dt_halvings;
    std::optional<Size> store_every;
    bool start_from_dc_op = false;
    std::optional<bool> enable_substep_state_correction;
    std::optional<bool> discontinuity_restart;
    /// The split's snap, a fraction of dt (None: the driver's 1e-6).
    std::optional<Real> split_snap;
    std::optional<bool> resolution_diagnostics;
    std::optional<Real> inductor_freeze_di_max, inductor_abs_clamp;

    /// Which code stamps the Newton kinds (add-unified-device-interface).
    /// Unset: Defaults::device_path (a request only when set: the exact
    /// engine refuses an explicit 'interface', stamps its own otherwise).
    std::optional<device::DevicePath> device_path;

    // Every engine.
    bool auto_regularize = true;
    std::optional<Real> voltage_sanity_factor;

    /// add-parameter-sensitivities group 5: names on pwl / trbdf2 (the
    /// exact engine's run is composed in Python).
    std::vector<std::string> sensitivities;
};

/// A run option that is invalid whatever the engine.
class OptionsError : public std::invalid_argument, public PulsimError {
public:
    OptionsError(std::string option, const std::string& message)
        : std::invalid_argument(message), option_{std::move(option)} {}
    [[nodiscard]] const std::string& option() const noexcept { return option_; }
private:
    std::string option_;
};

/// The table rows `o` requests (an option set to a value some engine may
/// not honour), in table order.
[[nodiscard]] inline std::vector<std::string_view>
requested_options(const RunOptions& o) {
    std::vector<std::string_view> r;
    auto on = [&](bool hit, std::string_view n) { if (hit) r.push_back(n); };
    on(o.rtol.has_value(), "rtol");
    on(o.atol.has_value(), "atol");
    on(o.dt_init.has_value(), "dt_init");
    on(o.stiffness_threshold.has_value(), "stiffness_threshold");
    on(o.h_bdf2.has_value(), "h_bdf2");
    on(o.start_from_dc_op, "start_from_dc_op");
    on(o.enable_nonlinear_refresh.has_value(), "enable_nonlinear_refresh");
    on(o.max_newton_iterations.has_value(), "max_newton_iterations");
    on(o.max_event_iterations.has_value(), "max_event_iterations");
    on(o.strict_event_iterations, "strict_event_iterations");
    on(o.max_dt_halvings.value_or(0) != 0, "max_dt_halvings");
    on(o.store_every.value_or(1) != 1, "store_every");
    on(o.tol_newton_dx.has_value(), "tol_newton_dx");
    on(o.tol_newton_res.has_value(), "tol_newton_res");
    on(o.enable_newton_line_search.value_or(false), "enable_newton_line_search");
    on(o.enable_newton_lm.value_or(false), "enable_newton_lm");
    on(o.newton_roundoff_budget.has_value(), "newton_roundoff_budget");
    on(o.interp_tol.has_value(), "interp_tol");
    on(o.edge_limits.has_value(), "edge_limits");
    on(o.enable_substep_state_correction.value_or(false),
       "enable_substep_state_correction");
    on(o.discontinuity_restart.value_or(false), "discontinuity_restart");
    on(o.split_snap.has_value(), "split_snap");
    on(o.resolution_diagnostics.value_or(false), "resolution_diagnostics");
    on(o.inductor_freeze_di_max.has_value(), "inductor_freeze_di_max");
    on(o.inductor_abs_clamp.has_value(), "inductor_abs_clamp");
    on(o.integrator_esdirk43, "integrator");
    on(o.mode_selection != ModeSelection::Legacy, "mode_selection");
    on(o.control_tick_state, "control_tick");
    on(o.device_path.value_or(device::DevicePath::Legacy) != device::DevicePath::Legacy,
       "device_path");
    // Keep table order (the order refusals are listed in).
    std::vector<std::string_view> ordered;
    for (const auto& spec : kRunOptionTable) {
        for (auto n : r) {
            if (n == spec.name) { ordered.push_back(n); break; }
        }
    }
    return ordered;
}

/// The requested options engine `e` does not honour, in table order.
[[nodiscard]] inline std::vector<std::string_view>
option_refusals(const std::vector<std::string_view>& requested, Engine e) {
    std::vector<std::string_view> out;
    for (auto n : requested) {
        const auto* spec = find_option(n);
        if (spec != nullptr && !spec->honoured_by(e)) out.push_back(n);
    }
    return out;
}

// ---- Resolution for today's drivers (exactly what simulate() did) ----------

/// The fixed-step driver's options. Throws OptionsError on a value no
/// engine accepts (a zero step, store_every = 0, a zero Newton budget).
[[nodiscard]] inline solver::SimulationOptions
to_simulation_options(const RunOptions& o) {
    solver::SimulationOptions s;
    s.t_start = o.t_start;
    s.t_end = o.t_end;
    s.dt = o.dt.value_or(Real{0});
    if (o.store_every) {
        if (*o.store_every < 1) {
            throw OptionsError("store_every",
                "simulate(store_every=0): must be >= 1 (1 records every step)");
        }
        s.store_every = *o.store_every;
    }
    if (o.max_newton_iterations) {
        if (*o.max_newton_iterations < 1) {
            throw OptionsError("max_newton_iterations",
                "simulate(max_newton_iterations=0): must be >= 1 (None keeps "
                "the default, 50)");
        }
        s.max_newton_iterations = *o.max_newton_iterations;
    }
    if (o.max_event_iterations) s.max_event_iterations = *o.max_event_iterations;
    s.strict_event_iterations = o.strict_event_iterations;
    if (o.max_dt_halvings) s.max_dt_halvings = *o.max_dt_halvings;
    if (o.tol_newton_dx) s.tol_newton_dx = *o.tol_newton_dx;
    if (o.tol_newton_res) s.tol_newton_res = *o.tol_newton_res;
    if (o.enable_newton_line_search) {
        s.enable_newton_line_search = *o.enable_newton_line_search;
    }
    if (o.enable_newton_lm) s.enable_newton_lm = *o.enable_newton_lm;
    if (o.newton_roundoff_budget) {
        s.newton_roundoff_budget = *o.newton_roundoff_budget;
    }
    // The restart rule's default, then the split's, which follows the rule
    // (as simulate() resolves them; mmc_arms runs pass the rule explicitly).
    s.discontinuity_restart =
        o.discontinuity_restart.value_or(Defaults::discontinuity_restart);
    s.enable_substep_state_correction = o.enable_substep_state_correction.value_or(
        s.discontinuity_restart && Defaults::substep_state_correction);
    if (o.control_tick_state) s.split_snap = Defaults::split_snap_state;
    s.control_tick_state = o.control_tick_state;
    if (o.split_snap) {
        // run_transient's own range; !(>=) also refuses NaN.
        if (!(*o.split_snap >= Real{1e-12} && *o.split_snap <= Real{0.25})) {
            throw OptionsError("split_snap",
                "simulate(split_snap=...): must be a finite fraction of dt in "
                "[1e-12, 0.25] (None keeps the default, 1e-6; 2.1.0's was 0.01)");
        }
        if (!s.enable_substep_state_correction) {
            throw OptionsError("split_snap",
                "simulate(split_snap=...): event splitting is off "
                "(enable_substep_state_correction is not True), so the snap "
                "would do nothing; turn the split on or drop split_snap");
        }
        s.split_snap = *o.split_snap;
    }
    s.on_impulse_error = o.on_impulse == OnImpulse::Error;
    s.mode_selection = static_cast<int>(o.mode_selection);
    s.mode_guard = o.mode_guard;
    s.device_path = o.device_path.value_or(Defaults::device_path);
    s.sensitivities = o.sensitivities;
    if (o.resolution_diagnostics) {
        s.resolution_diagnostics = *o.resolution_diagnostics;
    }
    // 0 is the documented OFF of both guards (and the driver's default).
    if (o.inductor_freeze_di_max && *o.inductor_freeze_di_max > Real{0}) {
        s.inductor_freeze_di_max = *o.inductor_freeze_di_max;
    }
    if (o.inductor_abs_clamp && *o.inductor_abs_clamp > Real{0}) {
        s.inductor_abs_clamp = *o.inductor_abs_clamp;
    }
    return s;
}

/// The variable-step driver's options (tick periods are attachments).
[[nodiscard]] inline solver::TrBdf2Options
to_trbdf2_options(const RunOptions& o) {
    solver::TrBdf2Options s;
    s.t_start = o.t_start;
    s.t_end = o.t_end;
    s.rtol = o.rtol.value_or(Defaults::rtol_variable);
    s.atol = o.atol.value_or(Defaults::atol_variable);
    // 0 = the kernel picks (fastest periodic source, narrowest pulse).
    s.h_init = o.dt_init.value_or(Real{0});
    s.h_max = o.dt.value_or(Real{0});
    if (o.store_every && *o.store_every < 1) {   // applied after the run (Simulation::run)
        throw OptionsError("store_every",
            "simulate(store_every=0): must be >= 1 (1 records every step)");
    }
    if (o.max_event_iterations) {
        // 0 turns the fixed engine's diode iteration off; the variable
        // step's event localisation has no off switch (it used to be
        // dropped here in silence and 16 applied).
        if (*o.max_event_iterations == 0) {
            throw UnsupportedError("trbdf2", "max_event_iterations", "", "",
                "simulate(engine='trbdf2', max_event_iterations=0): 0 turns "
                "the fixed-step diode iteration off; the variable-step "
                "engine's event localisation has no off switch. Pass a "
                "count >= 1, or engine='pwl' with a dt.");
        }
        s.max_event_iterations = *o.max_event_iterations;
    }
    if (o.max_newton_iterations) {
        if (*o.max_newton_iterations < 1) {
            throw OptionsError("max_newton_iterations",
                "simulate(max_newton_iterations=0): must be >= 1 (None keeps "
                "the default, 50)");
        }
        s.max_newton_iterations = *o.max_newton_iterations;
    }
    // A value, as on the fixed engine (0 used to mean "default" here).
    if (o.tol_newton_dx) s.tol_newton_dx = *o.tol_newton_dx;
    if (o.tol_newton_res) s.tol_newton_res = *o.tol_newton_res;
    s.enable_newton_line_search = o.enable_newton_line_search.value_or(false);
    s.enable_newton_lm = o.enable_newton_lm.value_or(false);
    if (o.newton_roundoff_budget) {
        s.newton_roundoff_budget = *o.newton_roundoff_budget;
    }
    s.on_impulse_error = o.on_impulse == OnImpulse::Error;
    s.device_path = o.device_path.value_or(Defaults::device_path);
    s.mode_selection = static_cast<int>(o.mode_selection);
    s.integrator = o.integrator_esdirk43 ? 1 : 0;
    s.sensitivities = o.sensitivities;
    if (o.interp_tol) {
        if (!(*o.interp_tol >= Real{0}) || !std::isfinite(*o.interp_tol)) {
            throw OptionsError("interp_tol",
                "simulate(interp_tol=...): must be a finite number >= 0 "
                "(0 switches the stage-point interpolation test off)");
        }
        s.interp_tol = *o.interp_tol;
    }
    s.edge_limits = o.edge_limits.value_or(false);
    return s;
}

}  // namespace pulsim::sim
