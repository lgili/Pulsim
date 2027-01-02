#pragma once

// =============================================================================
// Pulsim — Layer 5: SimulationResult (transient output container)
// =============================================================================
//
// `pulsim-v2-solver-and-events` Phase 1.
//
// Value-type aggregate holding the recorded `(t, x)` pairs from
// `run_transient`. Two parallel vectors:
//   * `times[k]`  → simulation time of sample k
//   * `states[k]` → state vector at `times[k]`
//
// `reserve(n)` pre-allocates both; `run_transient` calls it
// before the time-stepping loop to avoid per-step reallocation.
//
// v2.0 Phase 1 (audit finding `waveform-storage-vector-of-vectors`):
// `states` is no longer a `std::vector<Vector>` (one heap block per
// sample) but a `StateTrajectory` — ONE contiguous row-major
// buffer, allocated once, handed to Python as a zero-copy 2-D
// numpy view. The read API (`states[k]`, `size()`, `back()`,
// range-for) is unchanged except that element access yields an
// `Eigen::Map<const Vector>` by value; bind with `const auto&` or
// `const Vector&`, never a non-const `auto&`.
//
// Decimation now exists too: `SimulationOptions::store_every`
// records every m-th step (a PURE stride — steps 0, m, 2m, …, so
// the recorded grid stays strictly uniform at m·dt; the final step
// is included only when it lands on the stride), so a long
// high-fidelity run no longer has to hold every sample.

#include "pulsim/numeric/dense.hpp"
#include "pulsim/sim/error.hpp"
#include "pulsim/device/device_state.hpp"
#include "pulsim/numeric/types.hpp"
#include "pulsim/record/grid.hpp"
#include "pulsim/solver/state_trajectory.hpp"
#include "pulsim/solver/step/controllers.hpp"
#include "pulsim/thermal/device_losses.hpp"
#include "pulsim/topology/switch_state.hpp"

#include <limits>
#include <algorithm>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <stdexcept>
#include <vector>

namespace pulsim::solver {

/// Layer 5 V2.2 — sub-step commutation timing diagnostic.
/// `t_estimated` is the linear-interpolated zero crossing of the
/// watched signal (v_diode − turn_on_voltage for both directions on
/// the pwl engine, see run_transient's interp_commutation_time)
/// between two grid points; with the fixed-step event split on it is
/// the located crossing the step was split at (not a grid index). The
/// state vectors
/// themselves remain at the dt grid; only the COMMUTATION
/// timestamp is sub-step accurate.
/// add-branch-form-ideal-switch D4: one impulsive re-initialisation. The
/// mode entered at `t` makes `states` dependent (sum_j s_j x_j = d); the
/// states jump by the projection x+ = x- - M^-1 K^T lambda with M = L (a
/// cut-set: lambda is the flux in V*s) or C (a capacitor loop: the charge
/// in C), and `dW = lambda * (K x- - d) / 2` J leaves the circuit.
struct ReinitRecord {
    Real t = 0;                      ///< start of the step that carried it
    std::string kind;                ///< "cut_set" | "capacitor_loop"
    std::vector<std::string> devices;  ///< the ideal elements involved
    std::vector<std::string> states;   ///< the inductors / capacitors
    Real lambda = 0;                 ///< V*s (cut-set) or C (loop), signed
    Real dW = 0;                     ///< energy removed [J], >= 0
    Real projection_gap = 0;         ///< max |x_proj - x(t+h)| over states
    long sample = -1;                ///< stored sample of the pulse, or -1
    /// The switch the impulsive energy is booked to (task 6.4): the gated
    /// element of the structure whose state changed on the step, else any
    /// gated element that changed (a gate forcing a diode into the mode),
    /// else the structure's first element. A `pwl` capacitor loop found by
    /// the restart's jump test: the first element (branch order) that
    /// conducts after the event. Empty: not attributed.
    std::string cause;
    /// A capacitor loop's impulse charge [C] through each of `devices`, in the
    /// branch's from -> to direction (the sign of its current), where KCL at
    /// one of its terminals decides it (NaN where it does not). Empty: the
    /// engine attributes no charge (cut sets, ideal-element records, older
    /// results). res.avg / res.integral / the loss summary add it.
    std::vector<Real> charges;
    /// An inductor cut's impulse volt-seconds [V·s] at each node of `area_nodes`
    /// (pwl::impulse_node_areas; NaN where the instant's network does not decide
    /// it; nodes left out hold none). res.avg / res.integral add it to v(node).
    std::vector<std::string> area_nodes;
    std::vector<Real> areas;
    /// The exact engine's per-device share of dW [J] for each of `energy_devices`
    /// (a projected collapse split by each switch / diode's law over the collapsed
    /// transient); dW minus their sum is booked to the cause. Empty: dW is the cause's.
    std::vector<std::string> energy_devices;
    std::vector<Real> energies;
};

/// add-complementarity-mode-selection on pwl: one decision site where the
/// settle and the LCP chose different diode modes ('shadow').
struct ModeDisagreement {
    Real t = 0;                    ///< end of the site's step
    std::string site;              ///< "step" | "restart" | "substep" | "static"
    std::string settle_mode;       ///< diode bits in diode order, '1' = ON
    std::string lcp_mode;
    std::string previous_mode;     ///< the bits the site started from
    Size settle_rounds = 0;
    int pivots = 0;
    std::string status;
    int settle_consistent = -1;    ///< the engine's own law on the site's solve (1 / 0)
    int lcp_consistent = -1;
    Real settle_violation = 0;     ///< worst violation (V; ON: -i/g_on)
    Real lcp_violation = 0;
};

/// Counters of the LCP posed at pwl decision sites (task 8.1 names).
struct ModeReport {
    int mode = 0;                  ///< 0 settle, 1 'shadow', 2 'lcp'
    Size sites_step = 0, sites_restart = 0, sites_substep = 0, sites_static = 0;
    Size lcp_events = 0, lcps = 0, pivots_total = 0;
    int max_pivots_per_event = 0;
    Size ties = 0, widenings = 0, leak_pins = 0, pin_judgements = 0;
    Size capped = 0;               ///< tie passes shortened to the mode's next event (#24)
    Size unfixed = 0, enumerations = 0, nonunique_modes = 0, released = 0;
    Size shorted_held = 0, shorted_released = 0;   ///< ideal ports shorted by a loop (#34)
    Size gauge_released = 0;       ///< ON ports that only pinned a gauge island, released (F9)
    Size settle_rounds_total = 0;  ///< 'lcp': 0 on pwl / dsed; trbdf2: its cascades' flipping rounds (settle-first)
    Size mask_cycles = 0;          ///< 'lcp': 0 on pwl; trbdf2 ('lcp' / 'shadow'): chatter-guard give-ups
    Size inconsistent = 0;         ///< 'lcp': selected modes the site's solve violates (D6 step 4)
    Size port_solves = 0;
    Size port_matrices = 0;        ///< port matrices Z built (one per (mask, dt); reused after)
    Size quiet_sites = 0;          ///< 'lcp': sites whose start mode was kept (its solve reused)
    Size cached_sites = 0;         ///< 'lcp': sites decided by the LCP's last answer from that start mask
    Size crossings_kept = 0;       ///< 'lcp' (pwl): located crossings kept over a selection that reverted them inside the noise band
    Size errors = 0;
    std::string last_error;
    std::string passivity, passivity_device, passivity_kind;
    std::vector<ModeDisagreement> disagreements;
};

/// The default-mode guard on pwl (task 4b.3).
struct ModeGuardReport {
    bool enabled = false;
    Size checks = 0;               ///< settles judged
    Size repairs = 0;              ///< settled mode inconsistent, LCP mode applied
    Size confirmed = 0;            ///< inconsistent, the LCP returned the same mode
    Size failed = 0;               ///< no consistent LCP mode: the breach is kept
    Size settle_caps = 0;          ///< settles judged: round budget hit or mask cycle (dsed: #25)
    std::vector<Real> repair_times;
    std::vector<std::string> repair_diodes;
    std::vector<Real> repair_violations;
    ModeReport lcp;                ///< the repairs' LCP counters
};

struct CommutationEvent {
    Real  t_estimated;
    Index branch_id;
    bool  new_state;
};

/// Phase-0 fix #9 — one record per time step where the diode
/// event-iteration loop could NOT reach a stable diode state:
/// either the iteration budget ran out, or a mask CYCLE was
/// detected (mask A → B → A …, the classic un-hysteresed diode
/// pair around a resonant node, which no budget resolves).
///
/// Pre-fix behaviour was a hard throw that discarded the whole
/// run ("minutes of compute lost at t = 37 ms"). The solver now
/// accepts the last consistent solve, records this breach, and
/// continues; the Python layer surfaces a loud warning. Set
/// `SimulationOptions::strict_event_iterations = true` to
/// restore the old throw.
struct EventIterationBreach {
    Real t;                 ///< step time of the breach
    Size iterations;        ///< solves attempted this step
    bool cycle_detected;    ///< true = mask cycle, false = budget
};

/// v2.0 Phase 2 (B.4) — a step the solver could not take at the
/// nominal dt, and had to re-take as 2^`halvings` sub-steps.
///
/// The output grid is UNCHANGED: sub-steps are internal, and a
/// sample is still only recorded at a nominal grid point. What this
/// records is that the trajectory between two samples was integrated
/// more finely than the user asked for — which is a change in
/// accuracy, not in the sampling, and the user should be told.
struct DtRetry {
    Real t;             ///< step time that had to be re-taken
    Size halvings;      ///< 2^halvings sub-steps were used
    std::string reason; ///< what the nominal-dt attempt reported
};

/// v2.0 Phase 2 — a post-solve guard OVERWROTE the solver's answer
/// for an inductor's branch current.
///
/// `inductor_freeze_di_max` and `inductor_abs_clamp` do not solve
/// anything: they replace a number the solver produced with one the
/// user configured. That is sometimes the only way to get a run to
/// finish, but it means the current being plotted is the LIMIT, not
/// the circuit — on the drive this was written for, the reported
/// line current peaks at exactly 100.000 A because the clamp is
/// 100 A. A guard that fires is evidence the model is missing
/// something (usually a snubber across a path that opens), and the
/// user has to be told, or they will read the limit as physics.
///
/// One record per inductor that fired, not per step.
struct InductorGuardAction {
    Index branch_id = kInvalidIndex;
    Size freeze_count = Size{0};   ///< steps snapped back to i_prev
    Size clamp_count  = Size{0};   ///< steps hard-limited
    Real t_first = Real{0};        ///< when it first fired
    Real worst_solved = Real{0};   ///< largest |i| the solver produced
    Real reported_limit = Real{0}; ///< the |i| the user sees instead

    [[nodiscard]] Size total() const noexcept {
        return freeze_count + clamp_count;
    }
};

/// v2.0 Phase 4 — the COMPLETE state of a run at one instant.
///
/// `initial_state=` restores only the MNA vector and then INVENTS
/// the companion history from it (a capacitor gets i_prev = 0, an
/// inductor v_prev = 0), so resuming from it does not reproduce
/// the run: a continuous 2T RLC and a T-then-resume differ by
/// 2.3e-4 where a true resume is ~1e-15. A snapshot carries the
/// parts that were missing, so `resume_from=` is exact on the
/// fixed-step engine. TR-BDF2 fills one and resumes from one too,
/// to the run's own tolerance: its step controller's state (last
/// accepted h, the LTE history) is not carried, so the resumed
/// segment restarts from h_init.
struct SolverSnapshot {
    Real t = Real{0};
    /// Per control-tick source of the run, in registration order: its
    /// grid's origin and the index of its next instant (add-unified-
    /// event-queue). A resume passes the origins back, so the ticks stay
    /// on the run's grid. Empty: no ticks, or a snapshot older than pickle
    /// version 4.
    std::vector<Real> tick_origin;
    std::vector<std::uint64_t> tick_next_k;
    /// add-in-kernel-event-losses: the loss tracker's run state
    /// (LossTracker::save): pending heat, ledgers, events. Empty: no loss
    /// port, or a snapshot without the field (pickle field 17).
    std::vector<Real> loss_state;
    /// add-probes-and-recorders 0b.7: the in-loop recorders' run state
    /// (record::LoopFeed::save) and the signature of the recorders that
    /// wrote it. Empty: no recorder fed in the loop, or a snapshot without
    /// the field (pickle field 18).
    std::vector<Real> recorder_state;
    std::string recorder_spec;
    /// add-realistic-passives D18: the transmission lines' committed past
    /// (pwl::LineHistory::save). Empty: no line (pickle field 19, written
    /// only when non-empty, so a snapshot without a line pickles as before).
    std::vector<Real> line_state;
    /// MNA unknowns at `t`.
    Vector x;
    /// Every device state the run carries (add-unified-device-interface
    /// step 3): one flat vector in the blocks of
    /// `device::kStateBlocks` — the linear companion history, then the
    /// five stateful-device histories, each in its own to_flat() layout.
    /// Before the stateful histories were carried, a resume restored x
    /// and the linear companions while every stateful device restarted
    /// from its init value — measured: a saturable inductor lost 8 mWb of
    /// flux at the seam, a Coss went from 109.85 V to 0.28 V, an IGBT
    /// tail of 17.7 A vanished. No error was raised.
    std::vector<Real> dev_state;
    /// Instance count per block of `dev_state` (empty: the snapshot is a
    /// legacy payload, see `legacy`).
    std::vector<std::uint32_t> dev_layout;
    /// `device::DeviceStateLayout::signature()` of `dev_layout`.
    std::uint64_t layout_signature = 0;
    /// The solver-owned mode bits the next step starts from (which
    /// switched diodes conduct): bits that `switch_fn(t)` cannot
    /// reconstruct. Formerly `diode_on`.
    std::vector<bool> mask;
    /// The switch / diode mask STAMPED for the solve that produced
    /// `x` — one bit per switch-kind branch, in SwitchStateMask
    /// order: the record's last row
    /// (`SimulationResult::switch_state_bits`) whenever that row is
    /// the sample at `t`. It is not `diode_on` + switch_fn(t): where a
    /// run ends exactly on a gate edge, the variable-step engine
    /// stores the edge sample under the PRE-edge mask and then
    /// re-decides the diodes under the post-edge one, so `diode_on`
    /// (what the NEXT step starts from) and switch_fn(t) both describe
    /// the post-edge circuit while `x` is the pre-edge solve. A resume
    /// records this mask for its row 0, solved; empty when unknown
    /// (a hand-built or older snapshot), and that row is then flagged
    /// unsolved.
    std::vector<bool> stamped_mask;
    /// The named per-history fields of Pulsim 2.0 (`history`,
    /// `saturable_history`, …), used only when `dev_layout` is empty: a
    /// snapshot unpickled from 2.0, built by hand, or one whose named view
    /// was written. A resume converts them field by field, each history
    /// refusing a size mismatch by name. Removed with the views.
    struct LegacyPayload {
        std::vector<Real> history, saturable_history, coss_history,
            lauritzen_history, igbt_tail_history, pmsm_history;
    } legacy;

    [[nodiscard]] bool is_legacy() const noexcept { return dev_layout.empty(); }
    [[nodiscard]] device::DeviceStateLayout layout() const {
        device::DeviceStateLayout l;
        for (std::size_t b = 0; b < device::kNumStateBlocks && b < dev_layout.size(); ++b) {
            l.count[b] = dev_layout[b];
        }
        return l;
    }
    /// One block, as the 2.0 named field held it.
    [[nodiscard]] std::vector<Real> view(device::StateBlock blk) const {
        if (is_legacy()) return legacy_field(blk);
        const auto l = layout();
        const auto off = static_cast<std::ptrdiff_t>(l.offset(blk));
        const auto n = static_cast<std::ptrdiff_t>(l.block_size(blk));
        if (static_cast<std::ptrdiff_t>(dev_state.size()) < off + n) return {};
        return {dev_state.begin() + off, dev_state.begin() + off + n};
    }
    /// Write one block through its 2.0 name: the snapshot becomes a
    /// legacy payload holding every block's current value.
    void set_view(device::StateBlock blk, std::vector<Real> v) {
        if (!is_legacy()) {
            for (std::size_t b = 0; b < device::kNumStateBlocks; ++b) {
                const auto k = static_cast<device::StateBlock>(b);
                legacy_field_ref(k) = view(k);
            }
            dev_state.clear();
            dev_layout.clear();
            layout_signature = 0;
        }
        legacy_field_ref(blk) = std::move(v);
    }

private:
    std::vector<Real> legacy_external_;
    [[nodiscard]] const std::vector<Real>& legacy_field(device::StateBlock b) const {
        return const_cast<SolverSnapshot*>(this)->legacy_field_ref(b);
    }
    std::vector<Real>& legacy_field_ref(device::StateBlock b) {
        switch (b) {
        case device::StateBlock::LinearCompanion: return legacy.history;
        case device::StateBlock::SaturableInductor: return legacy.saturable_history;
        case device::StateBlock::NonlinearCapacitor: return legacy.coss_history;
        case device::StateBlock::LauritzenDiode: return legacy.lauritzen_history;
        case device::StateBlock::IgbtTail: return legacy.igbt_tail_history;
        case device::StateBlock::PmsmMna: return legacy.pmsm_history;
        // add-external-device-abi: no 2.0 field; held here, not pickled in
        // the legacy payload (a legacy-converted external state then fails
        // the device's own size check on resume, by name)
        case device::StateBlock::ExternalDevice: return legacy_external_;
        }
        // A block appended after 2.0 has no named field: never alias one.
        throw std::logic_error(
            "SolverSnapshot: this device-state block has no 2.0 named field");
    }

public:
    /// The fixed-step grid `t` sits on, t == grid_origin + grid_step ·
    /// grid_dt to rounding (NaN: none — a variable-step or hand-built
    /// snapshot). A fixed-step resume with the same dt continues it, so
    /// the resumed trace is the continuous run's bit for bit.
    Real grid_origin = std::numeric_limits<Real>::quiet_NaN();
    Size grid_step = 0;
    Real grid_dt = std::numeric_limits<Real>::quiet_NaN();
    /// Set by the variable-step engine when the run ended exactly on a
    /// gate edge after replacing the device derivative slots: `x` is the
    /// pre-edge solve, the slots the post-edge ones. The fixed engine
    /// refuses to resume from it (it rings and fails at the next edge).
    bool post_edge_derivatives = false;
    /// With post_edge_derivatives: the device state before the slots moved
    /// (dev_state's layout), from which a resume reads its row 0, the
    /// left-limit row at `t` (DECISIONS #68). Empty: none, or a snapshot
    /// without it (pickle field 20's third value): row 0 then reads the
    /// post-edge slots, as before.
    std::vector<Real> pre_edge_dev_state;
    /// Restart steps still owed (discontinuity_restart): the rule takes
    /// the step of a discontinuity and the next two as SDIRK(2,2)
    /// steps, so a run stopped inside that window resumes it. 0 = none.
    Size restart_steps_left = 0;
    /// The run ended on a split step whose last piece started at an event
    /// (F-Z-3): the resumed first step probes as a time event at its start.
    /// Pickled (field 20; an older pickle loads false: a window step).
    bool restart_anchor_at_end = false;
    /// The step-size controller's state at `t`
    /// (refactor-unified-transient-stepper task 12): the variable-step
    /// engine's step memory. Empty (`Kind::None`) from the fixed engine,
    /// an older snapshot or a pickle older than version 5 (or than the
    /// device interface's 15-field version 4): the resumed controller starts
    /// from its initial step (exact in state, to tolerance in trajectory).
    step::ControllerState controller;
    /// The controllers' state at `t` (control graphs, C blocks), owned
    /// by the language binding that ran them; the solver never reads it
    /// and a copy of the snapshot shares it.
    std::shared_ptr<void> control_state;
    /// Continuous-rate control state (xc, xdot, xc_gamma, regions, cmp_states)
    /// when a compiled BlockChain with Continuous blocks ran in this solver.
    std::vector<Real> continuous_control_state;
    /// trbdf2: each switched diode's turn-off band state (on_peak, on_max,
    /// on_top of pwl::DiodeEventState, three per diode in registration
    /// order). Without it a run resumed 1 us before a current zero turned
    /// off 5e-7 s late. Empty: none recorded (another engine, or an older
    /// snapshot); the band then rebuilds from the first commits.
    std::vector<Real> diode_band;
    /// True once populated by a run.
    bool valid = false;
    /// Why a run left its snapshot invalid, when it knows (a route that keeps
    /// no snapshot): a resume from it is refused with this cause. Not pickled
    /// (an unpickled invalid snapshot is refused with the generic causes).
    std::string invalid_reason;
};

/// `m` as one bool per bit (SolverSnapshot::stamped_mask).
[[nodiscard]] inline std::vector<bool> mask_bits(
    const topology::SwitchStateMask& m) {
    std::vector<bool> out(static_cast<std::size_t>(m.size()));
    for (Size i = 0; i < m.size(); ++i) {
        out[static_cast<std::size_t>(i)] = m.get(i);
    }
    return out;
}

/// The snapshot's `stamped_mask` as a mask of `num_switches` bits, or
/// false when it carries none of that width (a hand-built or older
/// snapshot).
[[nodiscard]] inline bool snapshot_stamped_mask(
    const SolverSnapshot& s, Size num_switches,
    topology::SwitchStateMask& out) {
    if (s.stamped_mask.size() != static_cast<std::size_t>(num_switches)) {
        return false;
    }
    out = topology::SwitchStateMask(num_switches);
    for (Size i = 0; i < num_switches; ++i) {
        out.set(i, s.stamped_mask[static_cast<std::size_t>(i)]);
    }
    return true;
}

/// Newton linear-algebra counters of one run
/// (update-newton-persistent-solver). Zero on a run without Newton.
struct NewtonCounters {
    std::uint64_t solves            = 0;  ///< Newton calls
    std::uint64_t iterations        = 0;  ///< Newton iterations
    std::uint64_t analyses          = 0;  ///< symbolic analyses
    std::uint64_t factorizations    = 0;  ///< full numeric factorisations
    std::uint64_t factor_skips      = 0;  ///< factorisations skipped: J bit-equal to the last
    std::uint64_t partial_refactors = 0;  ///< low-rank refactors (stage B)
    std::uint64_t lm_attempts       = 0;  ///< LM factorisation attempts
    /// LM solves accepted with the residual under tol_res but the last step not
    /// under tol_dx: at the LM floor (no improving step) or after a stalled run
    /// of requested LM's plain finishing steps. simulate() warns when > 0.
    std::uint64_t lm_floor_accepts  = 0;
    /// Requested-LM solves that spent their budget damped and that a plain Newton
    /// retake from the solve's start finished instead.
    std::uint64_t lm_plain_retakes  = 0;
    /// pwl with declared nominals: step tests passed on a weak island's common mode (its step
    /// at the round-off of the island's summed KCL; pwl::newton_nominal_island_dx_ok).
    std::uint64_t nominal_island_accepts = 0;
    /// Iterations of each Newton call, in call order (saturates at 65535).
    std::vector<std::uint16_t> iterations_per_solve;
    /// pwl with declared nominals: non-empty when a nominal exceeded 10x the largest value its
    /// kind reached in the run's converged solves, so the cap replaced it (simulate() warns with it;
    /// Simulation.run_until does not: one segment's peaks are not the whole run's).
    std::string nominal_cap_note;
};

/// add-parameter-sensitivities group 5: the run's sensitivities, sampled at the start and at every accepted step
/// (the engine's own step times).
struct SensitivityTrace {
    std::vector<std::string> params;
    std::vector<Real> times;
    /// times.size() × params.size() × n_state, parameter-major per sample.
    std::vector<Real> states;
    Size n_state = 0;
    std::uint64_t n_sens_solves = 0;       ///< first back-substitutions
    std::uint64_t n_sens_iterations = 0;   ///< refinement back-substitutions
    /// back-substitutions (first + refinement) of attempts that were rejected
    std::uint64_t n_sens_discarded = 0;
};

struct SimulationResult {
    std::vector<Real> times;

    /// Newton counters of the run (update-newton-persistent-solver).
    NewtonCounters newton;

    /// Forward parameter sensitivities (`sensitivities=` on pwl / trbdf2);
    /// empty `params` when none were requested.
    SensitivityTrace sensitivity;

    /// v2.0 Phase 4 — the run's final state, complete enough to
    /// resume from exactly (`simulate(resume_from=...)`).
    SolverSnapshot final_snapshot;

    /// Recorded state samples, contiguous (v2.0 Phase 1).
    /// `states[k]` is the state at `times[k]`.
    StateTrajectory states;
    /// add-probes-and-recorders 7.5: non-empty when the run kept only
    /// selected probe columns (`what = Probes`): `states` was released and
    /// reading it refuses, naming this text (the option that withheld it).
    std::string states_withheld;

    /// v2.0 Phase 2 — steps re-taken at a reduced dt. Empty on a run
    /// that never needed one.
    std::vector<DtRetry> dt_retries;
    /// One line per floating capacitor island held to ground only by resistors that the
    /// common-mode correction (step/island_cm.hpp) found and did not correct: its node
    /// voltages to ground are set to round-off only (Python warns once per run).
    std::vector<std::string> floating_island_notes;

    /// pwl: SimulationOptions::store_every of the run (1: every step stored).
    /// A view that integrates the stored rows aliases on a decimated grid.
    Size store_every = 1;
    /// Steps taken as SDIRK(2,2) restart steps
    /// (SimulationOptions::discontinuity_restart). 0 with the rule off.
    Size n_restart_steps = 0;
    /// Factorisations made for the restart stages (one per mask at
    /// 2γ·dt, more only if the segment byte budget evicts). 0 off.
    Size n_restart_factorizations = 0;
    /// Steps split at an event inside them
    /// (SimulationOptions::enable_substep_state_correction). 0 off.
    Size n_split_steps = 0;
    /// Restart rule: event right limits that are not certified: a row whose
    /// solve did not converge or whose diode mode does not hold at t_e+ (no
    /// row is stored), or a located turn-off solved through g_off (the row
    /// is stored). 0 off.
    Size n_right_limit_fallbacks = 0;
    /// late turn-off rows withheld (their solved row reads the leftover through
    /// 1/g_off; the next step starts from the states) and, of them, those whose
    /// solve failed (also counted in n_right_limit_fallbacks)
    Size n_right_limit_late = 0, n_right_limit_late_failed = 0;
    /// pwl: of n_right_limit_fallbacks, the counted rows that need no word: those that
    /// ARE stored (a located turn-off solved through g_off, an in-step impulse's row)
    /// and those at a re-initialisation with no switch change (a source closing onto
    /// a capacitor: its ReinitRecord holds the jump). The rest are due rows that are
    /// missing (a decimated run has no event rows to tell them apart by)
    Size n_right_limit_solved = 0;
    /// Row 0 (pwl / trbdf2) kept the start vector because the Newton solve
    /// of the circuit's static laws (Shockley / PWL-Newton diode, level-1
    /// MOSFET / IGBT) at t_start did not converge (pwl/consistent_row.hpp).
    bool start_row_newton_failed = false;
    /// update-fixed-step-loop-bookkeeping loop counters (`res.counters`):
    /// `switch_fn` evaluations in the step loop, segment lookups the
    /// last-segment memo did not absorb, and rollback snapshots taken.
    /// add-fixed-step-resolution-diagnostics (`pwl` dynamic path).
    struct RingingRecord {
        Index var = kInvalidIndex;   ///< state-vector entry
        Real t_start = 0;            ///< end of the run's first alternating step
        Size length = 0;             ///< alternating steps in the run
        Real max_delta = 0;          ///< largest |x_k − x_{k−1}| in the run
    };
    struct Resolution {
        bool enabled = false;
        /// Per stored sample: max over the steps since the previous one
        /// of max_i (h/12)|f_{k+1} − 2f_k + f_{k−1}| / running peak |y_i|
        /// (f = dy/dt of capacitor voltage / inductor current). 0 where
        /// the stencil is invalid (mask change, restart, split, retry,
        /// source jump, first two steps).
        std::vector<Real> lte;
        Real lte_max = 0;
        Index lte_branch = kInvalidIndex;
        Real lte_time = 0;
        Size n_branches_covered = 0;
        /// Fraction of the steps with no estimate (stencil invalid): an
        /// unestimable run is not a resolved one.
        Real unestimated_fraction = 0;
        std::vector<RingingRecord> ringing;
    };
    Resolution resolution;
    Size switch_fn_calls = 0;
    Size segment_searches = 0;
    Size rollback_snapshots = 0;
    // Restart stage-2 fallback: backward-Euler re-tries, and those kept.
    Size stage2_retries = 0;
    Size stage2_be_kept = 0;
    Size stage2_retry_failures = 0;
    // A piece from a located V_f = 0 flip whose stage 2 was re-taken as backward
    // Euler: the SDIRK stage overshot a fast mode the flip excited (R(z) < 0)
    Size restart_monotone_pieces = 0;
    // Extra pieces of restart (sub)steps re-taken as sub-steps because neither SDIRK nor
    // the backward-Euler re-take judged a diode's turn-off against a fast mode (A)
    Size restart_substeps = 0;
    // The split's / restart rule's shortest piece next to a floating island a diode touches
    // (run_transient's piece_min), in steps: events this close to a step end are taken at it
    Real split_piece_min_dt = 0;
    // Of those, the (sub)steps inside a ramp of a Newton MOSFET / IGBT's gate source,
    // sub-stepped at the cap (2^max_dt_halvings pieces: the rate the gate creates is read
    // by no probe); a fast mode below γ²·h/2^max_dt_halvings stays in its piece
    Size restart_gate_ramp_caps = 0;
    // Event splitting: gate changes of a switch_fn with no edge oracle
    // that were not bisected (more than kMaxStepEvents in one step), and
    // steps whose event list overflowed (kMaxStepEvents or the per-step
    // search cap).
    Size unlocated_gate_steps = 0;
    Size split_event_overflows = 0;
    // Event splitting with an edge oracle (tasks 5.3/5.5): the declared
    // gate edges the steps met (a no-op edge inside a step is not one; an
    // edge within snap of a grid point is counted unread), and the step
    // events of any kind (gate edges, source and b_extra jumps) merged into
    // an earlier one closer than snap, so not landed at their own instant
    // (a gate pulse narrower than snap is lost; overflow has its own
    // counter). 0 without splitting.
    Size n_gate_events = 0;
    Size n_gate_events_unresolved = 0;
    // Event splitting with an opaque switch_fn (F-SB-2): gate changes
    // between a step's two samples (t_prev, t) bisected to split_snap*dt
    // and split at. A pulse that opens and closes between two samples is
    // not seen. 0 without splitting or with an oracle.
    Size n_gate_events_bisected = 0;
    // Event splitting: trial solves the diode-crossing locator took
    // (events::illinois on trapezoidal re-steps from the step start).
    Size split_locator_trials = 0;
    // ... and its give-ups (the chord kept: mixed directions, a signal
    // that does not bracket, a failed trial, the 40-trial cap)
    Size split_locator_giveups = 0;
    // The restart rule: steps cut at a diode turn-off located inside an
    // SDIRK step's stage 2 (the backward-Euler re-take confirmed it; the
    // locator's trials and give-ups are counted above) and, with the split,
    // at a current's ramp to zero inside a restart piece (consistent_start).
    Size n_restart_cuts = 0;
    // A cut's first piece whose stage 2 moved a diode the locator did not
    // find crossing at the cut: a real flip, not forced back to stage 1's mode.
    Size restart_piece1_flips_kept = 0;
    // The split: located V_f = 0 turn-offs not taken at their crossing (the
    // state and its right-limit row keep the locator's leftover, at most
    // slope·split_snap·dt per state): a circuit with a coupled winding or a
    // device refresh, or a crossing τ beyond the snap; the first one's time
    // (NaN: none).
    Size restart_crossings_unmoved = 0;
    Real restart_crossing_unmoved_t = std::numeric_limits<Real>::quiet_NaN();
    // add-unified-event-queue group 5: the fixed engine's control ticks
    // (one count per TickPlan source) and the largest lateness of a tick
    // on the grid (step time minus scheduled instant).
    std::vector<std::uint64_t> control_tick_counts;
    Real control_tick_jitter_max = Real{0};
    // add-branch-form-ideal-switch D3: structural passes run (one per
    // distinct mode of a circuit with an ideal branch-form element).
    Size mode_structure_checks = 0;
    /// Ideal diodes turned OFF because they closed a loop of sources and
    /// closed ideal elements (add-branch-form-ideal-switch D3).
    Size ideal_loop_releases = 0;
    /// add-branch-form-ideal-switch D4: impulsive re-initialisations.
    std::vector<ReinitRecord> reinit_records;
    /// add-complementarity-mode-selection on pwl.
    ModeReport mode_report;
    ModeGuardReport mode_guard;

    /// add-in-kernel-event-losses: one record per device with a loss
    /// port (events, energy totals), in set_device_losses order. Empty
    /// for a circuit without one.
    std::vector<thermal::DeviceLossRecord> device_losses;
    /// Heat (J) the run deposited into thermal nodes, and heat recorded
    /// in its last step that the next step would have deposited.
    /// injected + pending = every event plus every conduction energy.
    Real heat_injected = 0;
    Real heat_pending = 0;

    /// v2.0 Phase 2 — inductors whose current a post-solve guard
    /// overwrote. Empty unless `inductor_freeze_di_max` or
    /// `inductor_abs_clamp` was set AND actually fired.
    std::vector<InductorGuardAction> inductor_guard_actions;

    /// Phase-0 fix #9 — steps where diode event iteration hit a
    /// cycle or the budget. Empty on a fully-converged run.
    std::vector<EventIterationBreach> event_iteration_breaches;

    /// Per-step count of how many `cache.solve` invocations were
    /// needed before the diode state stabilised. Parallel to
    /// `times` and `states`. Zero means "first solve was already
    /// consistent" (no diode flips, or no diodes in the circuit
    /// at all).
    ///
    /// Diagnostic only — Layer 5 V2.1 populates it when diodes
    /// are present; otherwise it's left empty (Layer 5 V0/V1
    /// behaviour).
    std::vector<Size> event_iteration_count;

    /// Layer 5 V2.2 — list of estimated commutation times for
    /// every diode flip detected during the simulation. Ordered
    /// by `t_estimated`. Empty if no diodes are in the circuit
    /// or no flips occurred.
    std::vector<CommutationEvent> commutation_events;

    // -----------------------------------------------------------------
    // Per-sample record of the STAMPED switch / diode mask.
    // -----------------------------------------------------------------
    //
    // `switch_state_bits` holds, for every stored sample k, the
    // SwitchStateMask the solver STAMPED for the solve that produced
    // `states[k]` — the mask whose conductances are consistent with
    // the stored vector, so a switched branch's current is exactly
    //     i_k = (bit ? g_on : g_off) · v_k
    // (minus g_on·V_f for an ON SwitchedDiode with forward drop V_f).
    // It is NOT the mask the step after it starts with: a PWL diode
    // whose voltage crosses V_th in the last solve of a step is
    // re-decided by `update_from_state` AFTER that solve, and on the
    // variable-step engine an event landing is committed under the
    // PRE-commutation mask before the bits flip. The voltage alone
    // cannot recover it (a conducting diode with g_on = 1e3 carrying
    // 48 A sits at 48 mV, inside 0 < v_D < V_th, where ON and OFF
    // are both self-consistent), which is why it is recorded here.
    //
    // Layout: flat, `switch_state_stride` = ceil(n/8) BYTES per
    // sample, bit i of the mask in byte i/8 at bit i%8 (LSB first —
    // numpy's unpackbits(bitorder='little')). Bit i is the
    // SwitchStateMask index `switch_index_of` returns (Switch-kind
    // branches in builder order; a MOSFET's body diode is its own
    // bit, interleaved with the switches). Parallel to `times`:
    // bits.size() == times.size() * stride. Byte-packed rather than
    // word-packed so a converter with a handful of switches pays one
    // byte per sample, not eight.
    //
    // `switch_state_unsolved` lists the (few) sample indices whose
    // state was NOT produced by a solve under the recorded mask —
    // today only a sample 0 seeded from `initial_state`, for which
    // the recorded mask is the bits the solver CARRIED into the run,
    // not a solve (the state may come from a solve with a diode ON
    // that the carried bits have OFF). A `resume_from` sample 0 is
    // not listed when the snapshot carries `stamped_mask` (the mask of
    // the solve that produced its state, recorded as that row); one
    // without it (hand-built, or from before the field) is. Sparse,
    // so it costs nothing on a long run.
    //
    // Decimation (`SimulationOptions::store_every` > 1): row k is the
    // mask of the LAST solve before sample k, not of the whole stored
    // interval (t[k-1], t[k]], which spans several solves. KCL against
    // the record stays exact at every stored sample, but a time
    // fraction (duty) or a time integral over the stored grid then
    // aliases: a 50 kHz buck at dt = T/200 read M1 duty 0.5537 and
    // P_avg +14 % with store_every = 67 (0.5001 at store_every = 1).
    //
    // `has_switch_states` is false on a result no engine recorded
    // (a default-constructed or hand-built result); consumers must
    // then fall back and say so.
    std::vector<std::uint8_t> switch_state_bits;
    Size switch_state_stride = 0;
    Size num_switch_bits = 0;
    std::vector<Size> switch_state_unsolved;
    bool has_switch_states = false;
    /// Release group B (event samples): the RIGHT limits of the run, kept
    /// beside the samples (a stored sample at an event is its LEFT limit).
    /// `right_limit_index[j]` is the sample the j-th right limit belongs to
    /// (increasing), its state row `right_limit_states[j*w .. (j+1)*w)` (w =
    /// `event_limit_width`) and its mask `right_limit_switch_bits[j*nb ..]`
    /// (one byte 0/1 per switch bit, nb = `event_limit_switches`). A right
    /// limit is a STATE VALUE, x(t_e+), recorded only where something
    /// happens (F-SB-1): on the fixed engine under the restart rule, at a
    /// restart step that starts at an event (a gate edge, a source edge, a
    /// located split event) or whose start the impulse rule found jumping —
    /// each capacitor / inductor state continuous (x0) or moved by an ideal
    /// element's jump (x0 + J), every other unknown the event's mode solved
    /// there. Never a restart window's later steps, never t = 0 unless the
    /// start is a probed jump. The lines' quadrature starts are not here
    /// (StepLines in loss_tracker.hpp). `inner_event_*`: an event INSIDE a fixed step
    /// (the event split): after sample `inner_event_after[j]`, at
    /// `inner_event_times[j]`, the left limit (the sub-step that ended
    /// there, under its mask) and the right limit as above (a NaN row:
    /// none); also each piece of a sub-stepped restart interval (a solved
    /// state; right = left where nothing jumps), so the readers take the
    /// pieces' lines. `has_event_limits` false: no record (Python reads None).
    bool has_event_limits = false;
    Size event_limit_width = 0;
    Size event_limit_switches = 0;
    std::vector<Size> right_limit_index;
    std::vector<Real> right_limit_states;
    std::vector<std::uint8_t> right_limit_switch_bits;
    /// Time means of the trajectory between two stored rows, where the engine
    /// knows more than their chord (wave 26): the j-th covers
    /// [interval_mean_t0[j], interval_mean_t1[j]] (two stored sample times),
    /// its mean state row `interval_mean_states[j*w .. (j+1)*w)` (w = the
    /// state width). esdirk43: its b-weight quadrature over the step's stages
    /// (as the in-kernel losses). Readers match the rows by time and ignore an
    /// entry whose times are not two adjacent rows.
    std::vector<Real> interval_mean_t0, interval_mean_t1, interval_mean_states;
    /// trbdf2: how many right limits a step starts from: a gate edge's, a start
    /// settle's or a chatter break's (the rest are diode landings'). -1: not known
    /// (another engine, or the arrays were set).
    std::int64_t gate_edge_right_limits = -1;
    /// The stored rows that are no step's end (increasing): trbdf2's post-edge and
    /// post-event probe rows, the state a probe reached just after an event (the
    /// next step starts from the event's row, at its right limit). Every other row
    /// is a step's end. Empty on the other engines.
    std::vector<Size> probe_rows;
    std::vector<Size> inner_event_after;
    std::vector<Real> inner_event_times;
    std::vector<Real> inner_event_left, inner_event_right;
    std::vector<std::uint8_t> inner_event_left_bits, inner_event_right_bits;
    /// The lines a restart (sub)step is integrated on (StepLines in
    /// loss_tracker.hpp, what an in-loop recorder's integrals take): per
    /// line start after sample `quadrature_after[j]`, at
    /// `quadrature_times[j]` (the sample's own time, an inner event's, or a
    /// mixed step's held-pieces time), the row the line starts from
    /// (`quadrature_states`, width `event_limit_width`; mask
    /// `quadrature_switch_bits`). `quadrature_held[j]`: a held-pieces row
    /// (the line before it is held at its start, no event there). Not state
    /// values (the right limits above are): integration starts only. Empty
    /// without the restart rule.
    std::vector<Size> quadrature_after;
    std::vector<Real> quadrature_times, quadrature_states;
    std::vector<std::uint8_t> quadrature_switch_bits, quadrature_held;
    /// In a run with a static Newton law (empty otherwise), per line start: `c` (NaN: the
    /// start is a solved state) and the stage-1 state X1 (width `event_limit_width`) of a
    /// start that is the stage combination q = c·X1 + (1 − c)·X2, so a reading nonlinear in
    /// the state takes c·r(X1) + (1 − c)·r(X2) there, not r(q) (ll13's freewheel diode read
    /// 1.7e8 A at q; its stage values give the step's charge and energy).
    std::vector<Real> quadrature_stage_c, quadrature_stage1;

    /// add-pwl-igbt-and-thyristor 2.2: per sample, the gate bit `g` each
    /// gated device was decided under (the COMMANDED state; the stamped
    /// conduction state is `switch_state_bits`), same layout: a gated
    /// device's bit at its switch index, every other bit 0. Empty in a
    /// circuit without a gated device.
    std::vector<std::uint8_t> gate_state_bits;
    /// Set by an engine for the duration of its run only (it reads the
    /// engine's diode state); `record_switch_state` appends its mask.
    std::function<topology::SwitchStateMask()> gate_mask_fn;

    /// Transient Newton solves that ended at the iteration budget and
    /// were accepted at roundoff level (add-newton-roundoff-acceptance:
    /// stagnated ||dx|| below 1e-6·|x|, row-wise backward error at most
    /// 8 eps), the largest backward error among them, and its MNA row.
    Size newton_roundoff_accepts = 0;
    Real newton_roundoff_omega_max = 0;
    Index newton_roundoff_row = kInvalidIndex;
    /// Fixed engine: solves accepted with an isolated island's preflight tie
    /// stiffened (NewtonTieRetry) in the ladder walks that committed a step
    /// (probe solves of those walks included), and the largest residual they
    /// left on the ORIGINAL equations (the inf-norm: A on a KCL row).
    Size newton_tie_accepts = 0;
    Real newton_tie_residual_max = 0;

    /// add-probes-and-recorders D3: the grid the rows sit on and the run's
    /// engine-independent counters (set by the engine adapter).
    record::GridKind grid = record::GridKind::Uniform;
    record::RunStats stats;

    /// Start the record for a circuit with `num_switches` mask bits.
    /// Call once, before the first sample is stored.
    void begin_switch_state_record(Size num_switches, Size n_reserve = 0) {
        num_switch_bits = num_switches;
        switch_state_stride = (num_switches + 7) / 8;
        switch_state_bits.clear();
        gate_state_bits.clear();
        switch_state_unsolved.clear();
        if (n_reserve > 0 && switch_state_stride > 0) {
            switch_state_bits.reserve(n_reserve * switch_state_stride);
        }
        has_switch_states = true;
    }

    /// Append the mask stamped for the sample just pushed onto
    /// `times` / `states`. `solved = false` marks a sample whose
    /// state is not a solve under `m` (see `switch_state_unsolved`).
    void record_switch_state(const topology::SwitchStateMask& m,
                             bool solved = true) {
        if (!has_switch_states) {
            return;
        }
        pack_mask_(m, switch_state_bits);
        if (gate_mask_fn) pack_mask_(gate_mask_fn(), gate_state_bits);
        if (!solved && !times.empty()) {
            // Index of the sample just recorded (call this right
            // after pushing onto `times`).
            switch_state_unsolved.push_back(times.size() - 1);
        }
    }

    /// Replace the mask of the last recorded sample (row 0 solved under a
    /// start mode re-decided from the recorded one, pwl/consistent_row.hpp).
    void restamp_last_switch_state(const topology::SwitchStateMask& m) {
        if (!has_switch_states || switch_state_bits.size() < switch_state_stride) return;
        switch_state_bits.resize(switch_state_bits.size() - switch_state_stride);
        pack_mask_(m, switch_state_bits);
    }

    void pack_mask_(const topology::SwitchStateMask& m,
                    std::vector<std::uint8_t>& out) const {
        const Size nw = m.num_words();
        for (Size b = 0; b < switch_state_stride; ++b) {
            const Size w = b / 8;
            const std::uint64_t word = w < nw ? m.word(w) : 0ULL;
            out.push_back(static_cast<std::uint8_t>(
                (word >> (8 * (b % 8))) & 0xFFULL));
        }
    }

    /// Bit `bit` of the mask stamped for sample `k`.
    [[nodiscard]] bool switch_state(Size k, Size bit) const {
        const Size stride = switch_state_stride;
        if (!has_switch_states || bit >= num_switch_bits ||
            (k + 1) * stride > switch_state_bits.size()) {
            throw std::out_of_range(
                "SimulationResult::switch_state: no recorded mask bit "
                "for this (sample, switch)");
        }
        return ((switch_state_bits[k * stride + bit / 8] >> (bit % 8)) &
                1U) != 0U;
    }

    /// True when the record is present and parallel to `times`.
    [[nodiscard]] bool switch_states_complete() const noexcept {
        return has_switch_states &&
               switch_state_bits.size() ==
                   times.size() * switch_state_stride;
    }

    [[nodiscard]] Size num_steps() const noexcept {
        return times.size();
    }

    [[nodiscard]] bool empty() const noexcept {
        return times.empty();
    }

    /// Pre-allocate space for `n` samples on all internal
    /// vectors. Does NOT change `num_steps()` — capacity only.
    ///
    /// Pass `state_size` (v2.0 Phase 1) so the contiguous sample
    /// buffer can be allocated in ONE shot for the whole run; the
    /// no-size overload leaves it to the first recorded sample.
    void reserve(Size n) {
        times.reserve(n);
        states.reserve(n);
        event_iteration_count.reserve(n);
        if (switch_state_stride > 0) {
            switch_state_bits.reserve(n * switch_state_stride);
        }
    }

    void reserve(Size n, Index state_size) {
        states.set_state_size(state_size);
        reserve(n);
    }

    /// Estimated bytes held by the recorded waveform (contiguous
    /// sample buffer + the parallel time / diagnostic vectors).
    [[nodiscard]] std::size_t approx_bytes() const noexcept {
        return states.bytes() +
               times.size() * sizeof(Real) +
               event_iteration_count.size() * sizeof(Size) +
               switch_state_bits.size() + gate_state_bits.size() +
               newton.iterations_per_solve.size() * sizeof(std::uint16_t) +
               switch_state_unsolved.size() * sizeof(Size) +
               commutation_events.size() * sizeof(CommutationEvent) +
               event_iteration_breaches.size() *
                   sizeof(EventIterationBreach) +
               inductor_guard_actions.size() *
                   sizeof(InductorGuardAction) +
               // Each DtRetry carries the full Newton failure text
               // (a few hundred bytes with the row naming Phase 1
               // added), so the strings dominate the structs.
               [this] {
                   std::size_t n = 0;
                   for (const auto& r : dt_retries) {
                       n += sizeof(DtRetry) + r.reason.capacity();
                   }
                   return n;
               }();
    }
};

/// Thrown when a transient cannot continue — and it brings the run
/// with it.
///
/// v2.0 Phase 2. A simulation that dies at 90 % used to return
/// nothing at all: the exception carried a message and every sample
/// computed before the failure was destroyed with the stack. On a
/// run that takes minutes that is the difference between "here is
/// where it broke, and here is the waveform leading into it" and
/// "start again".
///
/// The default remains an exception, deliberately. Returning a
/// truncated result as if it were a whole one is exactly the silent
/// wrong answer this project keeps removing; a caller who wants the
/// partial trace has to ask for it by catching this type.
class SimulationAborted : public std::runtime_error, public PulsimError {
public:
    SimulationAborted(const std::string& what,
                       SimulationResult partial,
                       Real t_failed,
                       bool roundoff_budget = false)
        : std::runtime_error(what),
          partial_(std::move(partial)),
          t_failed_(t_failed),
          roundoff_budget_(roundoff_budget),
          singular_(singular_in_flight()) {
        // it captured the aborted engine's frame, which is unwinding
        partial_.gate_mask_fn = nullptr;
    }

    /// The step failed on a singular matrix (a SingularError was being
    /// handled when this was built); Python raises `pulsim.SingularError`.
    [[nodiscard]] bool singular() const noexcept { return singular_; }

    /// Everything that WAS computed, up to but not including the
    /// step that failed.
    [[nodiscard]] const SimulationResult& partial() const noexcept {
        return partial_;
    }

    /// The step time the solver could not reach.
    [[nodiscard]] Real t_failed() const noexcept { return t_failed_; }

    /// The run's Newton roundoff-acceptance budget was exhausted
    /// (pwl::NewtonRoundoffBudgetExceeded); Python raises
    /// `pulsim.NewtonRoundoffBudgetExceeded`, a SimulationAborted.
    [[nodiscard]] bool roundoff_budget() const noexcept {
        return roundoff_budget_;
    }

private:
    SimulationResult partial_;
    Real t_failed_;
    bool roundoff_budget_ = false;
    bool singular_ = false;
};

/// add-probes-and-recorders 8.1, `Decimate{n}` on the accepted grid
/// (`store_every = n` on trbdf2): after the run, keep stored rows 0, n,
/// 2n, ..., the last row, both rows on either side of every change of the
/// stored switch / gate mask, and every row a record points at (right
/// limits, re-initialisations, unsolved rows); remap those indices. So
/// every dropped row has the mask of both neighbours: the kept rows are
/// the full run's rows bit for bit and each merged interval is one mode
/// (only the quadrature between kept rows changes, never a jump). The run
/// stores every row first: peak memory is a full run's; the retained
/// result is the decimated size.
inline void decimate_accepted(SimulationResult& r, Size n) {
    const Size N = r.times.size();
    if (n <= 1 || N < 3) return;
    std::vector<std::uint8_t> keep(N, 0);
    for (Size k = 0; k < N; k += n) keep[k] = 1;
    keep[N - 1] = 1;
    const Size sw = r.switch_state_stride;
    auto mark_changes = [&](const std::vector<std::uint8_t>& bits) {
        if (sw == 0 || bits.size() != N * sw) return;
        for (Size k = 1; k < N; ++k) {
            if (!std::equal(bits.begin() + static_cast<std::ptrdiff_t>((k - 1) * sw),
                            bits.begin() + static_cast<std::ptrdiff_t>(k * sw),
                            bits.begin() + static_cast<std::ptrdiff_t>(k * sw))) {
                keep[k - 1] = keep[k] = 1;
            }
        }
    };
    mark_changes(r.switch_state_bits);
    mark_changes(r.gate_state_bits);
    for (const Size k : r.right_limit_index) if (k < N) keep[k] = 1;
    for (const Size k : r.inner_event_after) if (k < N) keep[k] = 1;
    for (const Size k : r.switch_state_unsolved) if (k < N) keep[k] = 1;
    for (const auto& rr : r.reinit_records) {
        if (rr.sample >= 0 && static_cast<Size>(rr.sample) < N) keep[static_cast<Size>(rr.sample)] = 1;
    }
    std::vector<Size> rows, new_of(N, 0);
    for (Size k = 0; k < N; ++k) {
        new_of[k] = rows.size();
        if (keep[k]) rows.push_back(k);
    }
    // wave 27: each kept interval's mean, time-weighted over the full run's
    // intervals it merges (exact: a mean is an integral over its length). A
    // sub-interval takes its stored mean (esdirk43) or else the full run's
    // line from its start's right limit, so a decimated res.avg reads the
    // undecimated one (the chord of the kept rows read 17.06 V for 23.9994 V
    // at store_every 10). An inner event or a restart-rule start inside keeps
    // the kept rows' line (no mean); a single-interval keep keeps its own.
    {
        const Size W = static_cast<Size>(r.states.cols());
        std::vector<std::uint8_t> split(N, 0);   // a line start other than the row's
        for (const Size k : r.inner_event_after) if (k < N) split[k] = 1;
        for (const Size k : r.quadrature_after) if (k < N) split[k] = 1;
        std::vector<Size> mean_of(N, N);   // interval k (ending at row k) -> its stored mean
        const Size M = r.interval_mean_t0.size();
        if (W > 0 && r.interval_mean_states.size() == M * W) {
            for (Size j = 0; j < M; ++j) {
                const auto it = std::lower_bound(r.times.begin(), r.times.end(), r.interval_mean_t1[j]);
                if (it == r.times.begin() || it == r.times.end() || *it != r.interval_mean_t1[j]) continue;
                const Size k = static_cast<Size>(it - r.times.begin());
                if (r.times[k - 1] == r.interval_mean_t0[j] && mean_of[k] == N) mean_of[k] = j;
            }
        }
        std::vector<Size> rl_of(N, N);   // row -> its right limit's slot
        if (r.right_limit_states.size() == r.right_limit_index.size() * W)
            for (Size j = 0; j < r.right_limit_index.size(); ++j)
                if (r.right_limit_index[j] < N) rl_of[r.right_limit_index[j]] = j;
        std::vector<Real> t0s, t1s, ms;
        Vector acc(static_cast<Index>(W));
        const Real* X = r.states.data();
        for (Size a = 0; W > 0 && r.states.size() == N && a + 1 < rows.size(); ++a) {
            const Size k0 = rows[a], k1 = rows[a + 1];
            if (k1 == k0 + 1) {   // one interval: its own mean, if it has one
                if (mean_of[k1] == N) continue;
                acc = Eigen::Map<const Vector>(r.interval_mean_states.data() + mean_of[k1] * W,
                                               static_cast<Index>(W));
            } else {
                acc.setZero();
                bool ok = true;
                for (Size k = k0 + 1; k <= k1 && ok; ++k) {
                    const Real hk = r.times[k] - r.times[k - 1];
                    if (mean_of[k] != N) {
                        acc += hk * Eigen::Map<const Vector>(r.interval_mean_states.data() + mean_of[k] * W,
                                                             static_cast<Index>(W));
                    } else if (split[k - 1]) {
                        ok = false;
                    } else {
                        const Real* s = rl_of[k - 1] != N ? r.right_limit_states.data() + rl_of[k - 1] * W
                                                          : X + (k - 1) * W;
                        acc += (Real{0.5} * hk) * (Eigen::Map<const Vector>(s, static_cast<Index>(W))
                                                   + Eigen::Map<const Vector>(X + k * W, static_cast<Index>(W)));
                    }
                }
                if (!ok) continue;
                acc /= r.times[k1] - r.times[k0];
            }
            t0s.push_back(r.times[k0]);
            t1s.push_back(r.times[k1]);
            ms.insert(ms.end(), acc.data(), acc.data() + W);
        }
        r.interval_mean_t0 = std::move(t0s);
        r.interval_mean_t1 = std::move(t1s);
        r.interval_mean_states = std::move(ms);
    }
    auto take = [&](auto& v, Size w) {   // a per-row table of width w
        if (w == 0 || v.size() != N * w) return;
        Size out = 0;
        for (const Size k : rows) {
            std::copy_n(v.begin() + static_cast<std::ptrdiff_t>(k * w), w,
                        v.begin() + static_cast<std::ptrdiff_t>(out * w));
            ++out;
        }
        v.resize(out * w);
        v.shrink_to_fit();
    };
    if (r.states.size() == N) r.states.keep_rows(rows);
    take(r.event_iteration_count, 1);
    take(r.resolution.lte, 1);
    take(r.switch_state_bits, sw);
    take(r.gate_state_bits, sw);
    take(r.times, 1);
    for (auto& k : r.right_limit_index) if (k < N) k = new_of[k];
    for (auto& k : r.inner_event_after) if (k < N) k = new_of[k];
    std::erase_if(r.probe_rows, [&](Size k) { return k >= N || !keep[k]; });
    for (auto& k : r.probe_rows) k = new_of[k];
    if (!r.quadrature_after.empty()) {   // a line start only where its step stays whole
        const Size w = r.event_limit_width, nb = r.event_limit_switches;
        Size out = 0;
        for (Size j = 0; j < r.quadrature_after.size(); ++j) {
            const Size k = r.quadrature_after[j];
            if (k + 1 >= N || !keep[k] || !keep[k + 1]) continue;
            r.quadrature_after[out] = new_of[k];
            r.quadrature_times[out] = r.quadrature_times[j];
            r.quadrature_held[out] = r.quadrature_held[j];
            std::copy_n(r.quadrature_states.begin() + static_cast<std::ptrdiff_t>(j * w), w,
                        r.quadrature_states.begin() + static_cast<std::ptrdiff_t>(out * w));
            std::copy_n(r.quadrature_switch_bits.begin() + static_cast<std::ptrdiff_t>(j * nb), nb,
                        r.quadrature_switch_bits.begin() + static_cast<std::ptrdiff_t>(out * nb));
            if (!r.quadrature_stage_c.empty()) {
                r.quadrature_stage_c[out] = r.quadrature_stage_c[j];
                std::copy_n(r.quadrature_stage1.begin() + static_cast<std::ptrdiff_t>(j * w), w,
                            r.quadrature_stage1.begin() + static_cast<std::ptrdiff_t>(out * w));
            }
            ++out;
        }
        r.quadrature_after.resize(out);
        r.quadrature_times.resize(out);
        r.quadrature_held.resize(out);
        r.quadrature_states.resize(out * w);
        r.quadrature_switch_bits.resize(out * nb);
        if (!r.quadrature_stage_c.empty()) {
            r.quadrature_stage_c.resize(out);
            r.quadrature_stage1.resize(out * w);
        }
    }
    for (auto& k : r.switch_state_unsolved) if (k < N) k = new_of[k];
    for (auto& rr : r.reinit_records) {
        if (rr.sample >= 0 && static_cast<Size>(rr.sample) < N) {
            rr.sample = static_cast<long>(new_of[static_cast<Size>(rr.sample)]);
        }
    }
}

}  // namespace pulsim::solver
