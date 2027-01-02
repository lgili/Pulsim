#pragma once

// =============================================================================
// Pulsim — a control value that is no finite number (NaN, +-inf)
// =============================================================================
//
// A non-finite control value used to be swallowed: a NaN duty held the switch OFF,
// +inf held it ON, and a PI clamp turned a NaN into its upper limit, so the run
// completed with a wrong answer. Every engine now stops with this error (a
// ValueError in Python) at the first such value that is USED: a switch gate, a PWM
// duty, a controlled source, or a block input on the way to one of them. A channel
// nothing in the circuit consumes (a monitoring quantity that is 0/0 at t = 0) does
// not stop the run: the control graph notes it once (blockchain/chain.hpp).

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
    std::string drives;    // what it reaches ("the gate of switch index 0"), "" when it is that itself

    NonFiniteControlError(std::string channel_, std::string block_, Real t_, Real value_,
                          std::string detail_, std::string drives_ = {})
        : std::domain_error(message(channel_, block_, t_, value_, detail_, drives_)),
          channel(std::move(channel_)), block(std::move(block_)), t(t_), value(value_),
          detail(std::move(detail_)), drives(std::move(drives_)) {}

    /// The fact only (what, where, when, what it drives): no diagnosis of its cause.
    static std::string message(const std::string& ch, const std::string& blk, Real t, Real v,
                               const std::string& detail, const std::string& drives = {}) {
        std::string where;
        if (!blk.empty()) where += std::format(" of block '{}'", blk);
        if (!ch.empty()) where += std::format(" on channel '{}'", ch);
        return std::format(
            "control: the {}{} is {} at t = {:.12g} s{}; the run is stopped rather than "
            "reading it as OFF / ON or as a limit. To hold a switch off, give the duty 0.",
            detail, where, v, t, drives.empty() ? std::string{} : ", and it drives " + drives);
    }
};

}  // namespace pulsim::events
