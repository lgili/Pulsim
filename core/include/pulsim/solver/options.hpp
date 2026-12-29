#pragma once

// =============================================================================
// Pulsim — Layer 5: SimulationOptions (fixed-dt time-stepping inputs)
// =============================================================================
//
// `pulsim-v2-solver-and-events` Phase 1.
//
// Value-type aggregate that holds the inputs to `run_transient`:
// the simulation window [t_start, t_end] and the fixed dt.
//
// `valid()` performs a self-check (finite values, dt > 0,
// t_end > t_start) — `run_transient` calls it and throws
// `std::invalid_argument` if invalid, so the user gets a clean
// error rather than a silent infinite loop.
//
// `expected_step_count()` is the size hint for output
// pre-allocation. It uses `floor((t_end - t_start) / dt) + 1` so
// the result includes both endpoint samples (at t_start and at
// t_end, or the last sample <= t_end if dt doesn't divide the
// span evenly).

#include "pulsim/device/device_path.hpp"
#include "pulsim/numeric/types.hpp"
#include "pulsim/sim/defaults.hpp"
#include "pulsim/solver/nominal_view.hpp"

#include <cmath>
#include <string>
#include <vector>

namespace pulsim::solver {

struct SimulationOptions {
    Real t_start = Real{0};
    Real t_end   = Real{0};
    Real dt      = Real{0};

    /// Output decimation (v2.0 Phase 1, audit finding
    /// `waveform-storage-vector-of-vectors`). Record every m-th
    /// step: sample j is step `j · store_every`, so the recorded
    /// grid stays STRICTLY UNIFORM at an effective step of
    /// `store_every · dt` — FFT / harmonic / ripple analysis on
    /// the result remains valid, it just runs at the coarser
    /// spacing. The solver still INTEGRATES at `dt`; only what is
    /// stored changes.
    ///
    /// 1 (default) records every step, exactly as v1.x did.
    ///
    /// Because the grid is kept uniform, the FINAL step is
    /// recorded only when `(expected_step_count() - 1)` is a
    /// multiple of `store_every`; choose a divisor of the step
    /// count when the exact end state matters (or leave it at 1).
    Size store_every = sim::Defaults::store_every;

    /// Per-step event-iteration cap. After each cache.solve,
    /// Layer 5 V2.1 re-solves with the updated diode state until
    /// it stabilises OR this many iterations have run.
    ///
    /// Default 16 — comfortable for typical PE workloads.
    /// Set to 0 to disable iteration (V2 behaviour).
    Size max_event_iterations = sim::Defaults::max_event_iterations;

    /// Phase-0 fix #9 — behaviour when the event iteration hits a
    /// mask CYCLE (diode pair flip-flopping A→B→A, which no budget
    /// resolves) or exhausts `max_event_iterations`.
    ///
    /// false (default): accept the last consistent solve, record an
    /// `EventIterationBreach` on the result, and CONTINUE — a
    /// multilevel run no longer dies at t = 37 ms after minutes of
    /// compute. true: restore the pre-v1.8 hard throw (paper-grade
    /// strictness).
    bool strict_event_iterations = false;

    /// Which code stamps the Newton kinds (add-unified-device-interface
    /// DECISIONS #23): the hand stamps (default, bit-identical) or every
    /// kind's law on the `device::Device` contract. A circuit with a kind
    /// not yet ported refuses `Interface` by name.
    device::DevicePath device_path = device::DevicePath::Legacy;

    /// add-parameter-sensitivities group 5: '<component>.<field>' names
    /// whose forward sensitivities the run carries (empty: none, no cost).
    std::vector<std::string> sensitivities;

    // ---- Newton (Layer 5 V4) ----------------------------------------
    //
    // When `run_transient` is called with a non-empty
    // `NonlinearRefreshFn`, each step's inner solve becomes
    // Newton-iterated. These fields control the inner Newton loop.

    /// Max Newton iterations per step. Default 50 — comfortable
    /// for the smooth-blend IdealDiode and other PE-typical
    /// nonlinearities.
    Size max_newton_iterations = sim::Defaults::max_newton_iterations;

    /// Newton convergence tolerance on ||dx||_inf. Default 1e-9.
    /// ABSOLUTE on purpose: an absolute step test is what keeps
    /// Newton off a spurious root (a scale-aware one let the DC
    /// cascade stop 10.67 V from the right answer). Do not loosen it
    /// to get past a Newton abort — that has produced silently wrong
    /// operating points (a flyback at 3.53 V instead of 15.31 V).
    /// One ulp of an inductor current is 2L/h·ε·|i| of residual, so at
    /// small h this test can be out of reach: transient solves that
    /// stagnate there are accepted on a row-wise backward error of at
    /// most 8ε instead (pwl::NewtonRoundoffAcceptance, counted in
    /// SimulationResult::newton_roundoff_accepts). DC never is.
    Real tol_newton_dx = sim::Defaults::tol_newton_dx;

    /// Newton convergence tolerance on ||residual||_inf.
    /// Default 1e-9. Absolute; same caveat as tol_newton_dx.
    Real tol_newton_res = sim::Defaults::tol_newton_res;

    /// Enable backtracking line search inside Newton
    /// (Layer 4 V4 / globalization). When `false` (default),
    /// plain Newton is used. When `true`, each Newton iteration
    /// halves the step size up to 8 times if the full step
    /// would increase the residual norm.
    bool enable_newton_line_search = false;

    /// Enable Levenberg-Marquardt damping (Layer 4 V5). Solves
    /// `(J + λ·I) · dx = -f` with adaptive λ — grows on
    /// rejected steps, shrinks on accepted ones. Handles
    /// stiffer problems than plain line search (the κ=20
    /// sinusoidal rectifier, etc.). Takes precedence over
    /// line search when both are enabled.
    bool enable_newton_lm = false;

    /// Newton roundoff-acceptance run budget: the most consecutive
    /// solves that may be accepted at roundoff with no converged solve
    /// between them (add-newton-roundoff-acceptance DECISIONS 10d). One
    /// more raises NewtonRoundoffBudgetExceeded, which no retry ladder
    /// swallows. A test handle; 130 = 10x the worst honest run.
    Size newton_roundoff_budget = sim::Defaults::newton_roundoff_budget;

    /// v2.0 Phase 2 (B.4) — local time-step reduction on a failed
    /// step.
    ///
    /// When the inner solve of a step throws — Newton will not
    /// converge, or the mask's matrix will not factorize — the run
    /// used to end there, discarding everything computed so far. A
    /// smaller step is the standard answer and a genuinely different
    /// problem: the trapezoidal companion's `2C/dt` grows as dt
    /// shrinks, which both improves the Jacobian's diagonal
    /// dominance and puts the previous state closer to the answer.
    ///
    /// So the step is rolled back and re-taken as 2 sub-steps of
    /// dt/2, then 4 of dt/4, up to `2^max_dt_halvings`. The run then
    /// continues at the nominal dt.
    ///
    /// THE OUTPUT GRID IS UNCHANGED. Sub-steps are internal; samples
    /// are still recorded only at nominal grid points, so
    /// `times[k] = t_start + k·dt` continues to hold exactly and an
    /// FFT of the result stays valid. Every reduction is recorded in
    /// `result.dt_retries`, because integrating an interval more
    /// finely than the user asked for is a change in accuracy they
    /// are entitled to know about.
    ///
    /// 0 disables the retry and restores the pre-v2.0 hard failure.
    /// The restart rule's sub-steps (a gate ramp, a fast mode) take at
    /// most 2^min(max_dt_halvings, 10) pieces per step; the retry ladder
    /// goes to 2^min(max_dt_halvings, 20).
    Size max_dt_halvings = sim::Defaults::max_dt_halvings;   // dt/64 floor

    /// Fixed-step event splitting (add-fixed-step-event-splitting).
    ///
    /// A step (t_{k-1}, t_k] that contains an event is split at it: a
    /// trapezoidal sub-step up to the event under the pre-event mask,
    /// then an SDIRK(2,2) restart step from the event to t_k (and the
    /// two grid steps after it, the restart window). Events: gate edges
    /// named by the schedule's `next_edge_after` (an opaque switch_fn
    /// keeps the restart rule's start-of-step sampling), built-in source
    /// jumps, and a diode crossing located by linear interpolation of
    /// `SwitchedDiode::crossing_signal` between x_{k-1} and the step's
    /// first solve (pre-event bits). Up to 8 events per step in time
    /// order; one within 1 % of dt of a boundary is taken at it.
    /// Samples stay on the uniform grid. REQUIRES
    /// `discontinuity_restart` (run_transient throws otherwise).
    /// Default `false`: off = the restart rule alone, bit for bit.
    bool enable_substep_state_correction = false;

    /// The split's snap, as a fraction of dt: an event this close to a
    /// step boundary is taken at it, events this close merge, a diode
    /// crossing is located to it and an opaque switch_fn edge is bisected
    /// to it. Default 1e-6 (G30's value, now for every run: 0.01 moved
    /// an edge up to dt/100, F-SB-2).
    Real split_snap = Real{1e-6};

    /// simulate()'s control_tick ('state' true, 'label' false): a label-time
    /// graph a function of the user's ticks during this run (the run cannot see
    /// it) follows it, as the graphs the run drives do (blockchain::RunTickScope).
    bool control_tick_state = true;

    /// Discontinuity restart (add-discontinuity-restart-rule). The step
    /// containing a discontinuity — a change of the stamped mask, a
    /// diode flip inside the step, a source jump (or a b_extra_fn jump
    /// declared through its next-jump oracle), the first step of a run
    /// that does not start consistent — and the next two are taken as
    /// Alexander SDIRK(2,2) steps (γ = 1 − 1/√2, L-stable) instead of
    /// trapezoidal ones: second order across events on the grid, no
    /// Nyquist alternation after them, resonant modes kept. It also makes the gate mask of the
    /// step (t_{k-1}, t_k] switch_fn(t_{k-1}) (start-sampled) and
    /// evaluates a pulse/PWM source at its LEFT limit on a jump that
    /// coincides with the step end. Off = the engine before the rule,
    /// bit for bit.
    bool discontinuity_restart = false;
    /// `b_extra_fn` declared linear between the grid instants (its
    /// `interpolate_between_steps` attribute; the bindings set this): a
    /// read strictly inside a step (a restart stage, a split piece) is the
    /// line between the values read at the step's two ends, not a call at
    /// that time. For a value a step_observer sets every step (a sampled
    /// ramp). Off: every read is a call at its time (a held value that
    /// jumps at the step start reads its new value), as before.
    bool b_extra_linear = false;
    /// add-branch-form-ideal-switch D4: a dependent mode (an inductor
    /// cut-set or a capacitor loop made by ideal elements) entered with
    /// inconsistent states is re-initialised by the SDIRK x3 restart and
    /// recorded in `SimulationResult::reinit_records`; true refuses the run
    /// at the first such event instead (`on_impulse='error'`).
    bool on_impulse_error = false;
    /// add-complementarity-mode-selection on the fixed engine: how PWL
    /// diodes are decided at each site (step, restart stage, split
    /// sub-step, static step). 0: the settle loop; 1 'shadow': the settle,
    /// and the LCP of the site's diode ports beside it (numbers unchanged,
    /// disagreements in SimulationResult::mode_report); 2 'lcp': the LCP
    /// decides, the settle does not run.
    int mode_selection = 0;
    /// Default-mode guard (task 4b.3): a settle that ends in a mode that
    /// violates a diode's own law (a mask cycle or an exhausted budget) is
    /// re-decided by the LCP. Off: the breach is kept as before.
    bool mode_guard = true;

    /// add-fixed-step-resolution-diagnostics: per-step normalised
    /// truncation estimate of the linear capacitors and inductors and a
    /// Nyquist-ringing detector over the state vector, recorded in
    /// `SimulationResult::resolution`. Read-only: the states are the
    /// same bit for bit either way; off skips both passes.
    bool resolution_diagnostics = false;   // opt-in (review M5: cost > 3 %)

    /// Floating-inductor freeze (post-solve guard).
    ///
    /// THIS DOES NOT SOLVE ANYTHING. It replaces a current the
    /// solver computed with a limit you configured, so on any step
    /// where it fires the trace shows YOUR NUMBER, not the circuit's.
    /// A guard that fires is evidence about the MODEL, and which
    /// evidence depends on the circuit: re-run with the guard off
    /// and a smaller dt, and if the current is unchanged it is the
    /// model's own trajectory rather than solver noise. Every firing
    /// is recorded in
    /// `result.inductor_guard_actions`, which the Python layer
    /// surfaces as a warning naming the device and the step count.
    /// The audit calls these confessions rather than features. They
    /// are kept because the 1 kW drive in `projects/inverters/
    /// pfc_vsi_drive` still depends on them — but note what that
    /// dependence turned out to BE: with the guard off, that run's
    /// line current is 294.51 A at dt = 2e-7, 5e-8 AND 1e-8, i.e.
    /// dt-independent to five figures. It is not solver garbage; it
    /// is the model diverging, exactly as that script's own
    /// docstring predicts ("the L001-C006-bridge tank rings
    /// unbounded ... there's no PFC current controller"). The clamp
    /// is substituting a limit for a missing control loop.
    ///
    /// When `> 0`, after each `cache.solve` the solver checks every
    /// tracked inductor's branch-current change against this bound
    /// (`|i_new − i_prev| > inductor_freeze_di_max`) and, if exceeded,
    /// overrides ``x[branch_var_id] = i_prev`` (freezes the state
    /// for that step). Catches the rare singular configurations
    /// where the inductor's loop has no closed conduction path —
    /// e.g. a rectifier in deep DCM or a series-blocking-diode that
    /// briefly disconnects the inductor — and prevents the solver
    /// from emitting unphysical i_L values (we observed ~1 kA spikes
    /// in a 1 kW drive).
    ///
    /// Set to 0 (default) to disable the guard. A typical bound for
    /// power-electronics circuits is `200 A` — that's well above any
    /// realistic step-to-step change at PWM rates (V_max·dt/L_min
    /// rarely exceeds 10 A per step) but cleanly catches the
    /// kiloamp-scale solver failures.
    Real inductor_freeze_di_max = Real{0};

    /// Absolute inductor-current clamp (post-solve guard).
    ///
    /// Same caveat as `inductor_freeze_di_max` above: this
    /// substitutes a limit for a computed current, and every firing
    /// lands in `result.inductor_guard_actions`.
    ///
    /// When `> 0`, after each solve every tracked inductor's branch
    /// current is hard-clamped to ``[-inductor_abs_clamp, +clamp]``.
    /// Catches the slow drift form of the floating-inductor failure
    /// where the solver gradually walks i_L past physical bounds at
    /// less than ``inductor_freeze_di_max`` per step (we observed
    /// i_L001 drifting to −1 kA at ~0.1 A/step in a rectifier in DCM).
    /// Typical PE-circuit bound: 100 A for a 1 kW drive, scaled by
    /// the design's rated current.
    Real inductor_abs_clamp = Real{0};

    // ---- Phase 2.4 adaptive RK selector (v1.5 schema, v1.6 wiring) --
    //
    // YAML-facing: lets users declare an adaptive integrator
    // (`dopri5`, `radau`) plus its tolerances inside `simulation:`.
    // Today only `"kernel"` is honoured by `run_transient` — Python
    // `simulate()` reads `integrator` and raises a clear
    // NotImplementedError for non-kernel choices, pointing at the
    // v1.6 cache refactor that will expose continuous-time (G, M, b)
    // for true DAE-aware RK integration.
    //
    // Recording the intent today keeps user YAML files
    // forward-compatible.

    /// Integrator name. `"kernel"` (default) uses the existing
    /// fixed-dt trap-companion run_transient. `"dopri5"` and
    /// `"radau"` are reserved for the v1.6 RK path. Anything
    /// else raises at the Python boundary.
    std::string integrator = "kernel";

    /// Relative tolerance for adaptive RK integrators. Ignored
    /// by `"kernel"`.
    Real rtol = sim::Defaults::rtol_variable;

    /// Absolute tolerance for adaptive RK integrators. Ignored
    /// by `"kernel"`.
    Real atol = sim::Defaults::atol_variable;

    /// Initial step-size for adaptive RK integrators (0 ⇒ auto
    /// via Hairer/Wanner heuristic). Ignored by `"kernel"`.
    Real dt_init = Real{0};

    [[nodiscard]] bool valid() const noexcept {
        // All three values must be finite (no NaN, no infinity).
        if (!std::isfinite(t_start) || !std::isfinite(t_end) ||
            !std::isfinite(dt)) {
            return false;
        }
        // Forward-progress invariants.
        if (dt <= Real{0}) {
            return false;
        }
        if (t_end <= t_start) {
            return false;
        }
        if (store_every == 0) {
            return false;   // would record nothing
        }
        return true;
    }

    /// Number of output samples that `run_transient` will record
    /// for valid options. Includes both endpoint samples — the
    /// loop visits k = 0, 1, …, N - 1 with t = t_start + k · dt
    /// and the last sample is the largest k such that
    /// `t_start + k · dt <= t_end`.
    ///
    /// FP robustness: when `(t_end - t_start)` should be an exact
    /// multiple of dt (the common case for user-friendly sims),
    /// floating-point can produce values like 499.99999999999983
    /// instead of 500.0. We add a tiny tolerance before floor so
    /// borderline cases land on the intended integer.
    [[nodiscard]] Size expected_step_count() const noexcept {
        if (!valid()) {
            return 0;
        }
        const Real span = t_end - t_start;
        // Number of FULL dt steps that fit in [t_start, t_end]. We
        // pad against tiny FP rounding (≈ 1 ULP) so that
        // mathematically-exact integer ratios don't lose a sample.
        const Real ratio = span / dt + Real{1e-9};
        return static_cast<Size>(std::floor(ratio)) + 1;
    }

    /// Number of samples actually RECORDED, i.e.
    /// `expected_step_count()` decimated by `store_every`
    /// (steps 0, m, 2m, … — ceil division). Equals
    /// `expected_step_count()` at the default `store_every = 1`.
    [[nodiscard]] Size expected_sample_count() const noexcept {
        const Size n = expected_step_count();
        if (n == 0 || store_every <= 1) {
            return n;
        }
        return (n + store_every - 1) / store_every;
    }

    /// add-variable-nominal-and-units 2.2: declared nominals (empty: the
    /// undeclared path). Read by run_transient's Newton step test (5.2).
    NominalView nominal{};
};

}  // namespace pulsim::solver
