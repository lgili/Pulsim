#pragma once

// =============================================================================
// Pulsim — the complementary-leg thresholds shared by the PWM helpers and
// the CarrierPwm modulator (split out of switch_schedule.hpp so that
// events/modulator.hpp, which the control graph includes, stays light)
// =============================================================================

#include "pulsim/numeric/pwm_phase.hpp"
#include "pulsim/numeric/types.hpp"
#include "pulsim/topology/switch_state.hpp"

#include <algorithm>

namespace pulsim::sources::detail {

/// Thresholds of one complementary HS/LS leg, as fractions of the
/// carrier period: HS on for u < hs_end, LS on for ls_start <= u <
/// ls_end, both off otherwise (dead time).
struct PairThresholds {
    Real hs_end;
    Real ls_start;
    Real ls_end;
};

enum class LegState : unsigned char { Off, High, Low };

[[nodiscard]] inline LegState pair_state(
    const pwm_phase::CyclePosition& p, const PairThresholds& th) noexcept {
    if (!pwm_phase::reached(p, th.hs_end)) return LegState::High;
    if (pwm_phase::reached(p, th.ls_start) &&
        !pwm_phase::reached(p, th.ls_end)) {
        return LegState::Low;
    }
    return LegState::Off;
}

/// Carrier shape of the SPWM helpers: a sawtooth (trailing-edge modulation, the
/// outgoing switch turns off `d` early) or a centre-aligned triangle.
enum class Carrier : unsigned char { Sawtooth, Triangle };

/// Thresholds of one leg on a centre-aligned (triangle) carrier, as fractions of the
/// period: HS nominally on for |u - 1/2| < duty/2, the dead time d carved d/2 each side
/// of both edges, so each switch loses d per period as on the sawtooth.
struct TriangleThresholds {
    Real ls_end;    ///< 1/2 - duty/2 - d/2
    Real hs_start;  ///< 1/2 - duty/2 + d/2
    Real hs_end;    ///< 1/2 + duty/2 - d/2
    Real ls_start;  ///< 1/2 + duty/2 + d/2
};

[[nodiscard]] inline TriangleThresholds triangle_thresholds(Real duty, Real d) noexcept {
    const Real c = Real{0.5} * duty;
    const Real h = Real{0.5} * d;
    return {Real{0.5} - c - h, Real{0.5} - c + h, Real{0.5} + c - h, Real{0.5} + c + h};
}

[[nodiscard]] inline LegState triangle_state(
    const pwm_phase::CyclePosition& p, const TriangleThresholds& th) noexcept {
    if (pwm_phase::reached(p, th.hs_start) && !pwm_phase::reached(p, th.hs_end)) {
        return LegState::High;
    }
    if (!pwm_phase::reached(p, th.ls_end) || pwm_phase::reached(p, th.ls_start)) {
        return LegState::Low;
    }
    return LegState::Off;
}

/// First edge after t of a triangle-carrier leg whose duty varies as duty_at(tau):
/// the four thresholds within the current period, or the next period start.
template <class DutyFn>
[[nodiscard]] inline Real triangle_next_edge(Real t, Real offset, Real T, Real d,
                                             DutyFn&& duty_at) {
    const auto p = pwm_phase::cycle_position(t, offset, T);
    Real best = pwm_phase::time_of(p, offset, T, Real{1});
    const Real sgn[4][2] = {{-1, -1}, {-1, 1}, {1, -1}, {1, 1}};   // (duty, d) signs
    for (const auto& s : sgn) {
        best = std::min(best, pwm_phase::next_varying_crossing(
            t, offset, T, p, [&](Real tau) {
                return Real{0.5} + s[0] * Real{0.5} * duty_at(tau) + s[1] * Real{0.5} * d;
            }));
    }
    return best;
}

inline void stamp_leg(topology::SwitchStateMask& mask, LegState s,
                      Size hs, Size ls) {
    if (s == LegState::High) mask.set(hs, true);
    if (s == LegState::Low) mask.set(ls, true);
}

}  // namespace pulsim::sources::detail

namespace pulsim::sources {
using Carrier = detail::Carrier;
}  // namespace pulsim::sources
