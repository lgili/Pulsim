#pragma once

// refactor-unified-transient-stepper task 14.1 (design D8), slice S1: the
// event-driven outer loop. A run is a sequence of segments; a segment is
// the D4 step loop (`step_once`) up to the next event instant, and the
// instant is processed once, by the first attempt of the segment that
// follows it.
//
// The outer loop ARMS the instant and the body runs it inside its `begin`,
// at the program point the engine ran it before (after `poll` and the
// engine's own attempt bookkeeping): an instant run before `poll` would
// reorder it against `should_continue` (DECISIONS 29).

#include "pulsim/solver/step/stepper.hpp"

namespace pulsim::step {

/// The run as segments. `at_instant()`: after an attempt, true when the
/// run stands at (or past) an instant the outer loop takes; it must hold
/// at every attempt start where the body's instant handler would act
/// (the handler keeps its own guards, so a true answer with nothing due
/// is harmless). `arm()`: the next attempt's begin runs the instant. The
/// first segment starts armed (the run's start is an instant). Returns
/// the last status, as `run`.
template <Integrator I, StepController C, class Body, class AtInstant, class Arm>
PULSIM_STEP_PHASE inline StepStatus run_segments(C& ctrl, Body& body,
                                                 AtInstant& at_instant, Arm& arm) {
    for (;;) {
        arm();
        StepStatus s;
        do {
            s = step_once<I>(ctrl, body);
            if (s != StepStatus::Accepted && s != StepStatus::Rejected) return s;
        } while (!at_instant());
    }
}

/// The same run with the end-of-landing slot (task 14.1, DECISIONS 31), for a
/// deciding body: `end_instant()` runs after every accepted attempt's
/// `commit` and before its `on_step`, so the instant an attempt landed on is
/// processed by the outer loop at the program point the body's commit
/// processed it before (the handler keeps its own guards).
template <Integrator I, StepController C, class Body, class AtInstant, class Arm,
          class EndInstant>
PULSIM_STEP_PHASE inline StepStatus run_segments(C& ctrl, Body& body,
                                                 AtInstant& at_instant, Arm& arm,
                                                 EndInstant& end_instant) {
    static_assert(body_decides<Body>());
    for (;;) {
        arm();
        StepStatus s;
        do {
            StepFrame f;
            s = step_attempt<I>(ctrl, body, f);
            if (s == StepStatus::Accepted) {
                end_instant();
                step_finish(ctrl, body, f);
            } else if (s != StepStatus::Rejected) {
                return s;
            }
        } while (!at_instant());
    }
}

}  // namespace pulsim::step
