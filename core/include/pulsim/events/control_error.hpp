#pragma once

// =============================================================================
// Pulsim — a control value that is no finite number (NaN, +-inf)
// =============================================================================
//
// A diverged controller or a NaN reference used to be swallowed: a NaN duty held
// the switch OFF, +inf held it ON, and a PI clamp turned a NaN into its upper
// limit, so the run completed with a wrong answer. Every engine now stops at the
// first such value with this error (a ValueError in Python).

#include "pulsim/numeric/types.hpp"

#include <format>
#include <stdexcept>
#include <string>
#include <utility>

namespace pulsim::events {

struct NonFiniteControlError : std::domain_error {
    std::string channel;   // the control channel, "" when not known
    std::string block;     // the block that produced it, "" when not known
    Real t;
    Real value;
    std::string detail;    // what held it ("output", "integrator state", "PWM duty")

    NonFiniteControlError(std::string channel_, std::string block_, Real t_, Real value_,
                          std::string detail_)
        : std::domain_error(message(channel_, block_, t_, value_, detail_)),
          channel(std::move(channel_)), block(std::move(block_)), t(t_), value(value_),
          detail(std::move(detail_)) {}

    static std::string message(const std::string& ch, const std::string& blk, Real t, Real v,
                               const std::string& detail) {
        std::string where;
        if (!blk.empty()) where += std::format(" of block '{}'", blk);
        if (!ch.empty()) where += std::format(" on channel '{}'", ch);
        return std::format(
            "control: the {}{} is {} at t = {:.12g} s (a diverged controller or a NaN / inf "
            "reference); the run is stopped rather than reading it as OFF / ON or as a limit. "
            "To hold a switch off, give the duty 0.",
            detail, where, v, t);
    }
};

}  // namespace pulsim::events
