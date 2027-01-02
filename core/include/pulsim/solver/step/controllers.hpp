#pragma once

// refactor-unified-transient-stepper, task 5.1 (design D6): the step-size
// controllers' state as explicit objects.
//
// `LteController` is the variable-step engine's step memory, moved out of
// `run_transient_trbdf2` as data: the proposal `h`, the post-gate-edge
// memory per edge parity, the post-diode-event SDIRK restart memory per
// (diode, direction), and the two factor laws. The driver still owns the
// decisions (when to reject, what to remember); the object is what a
// snapshot must carry for a variable-step resume to continue with the same
// next step (`save` / `load`, `ControllerState`).
//
// `FixedClock` is the fixed engine's grid: t = t0 + k·dt from an integer
// counter, never accumulated.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "pulsim/numeric/types.hpp"

namespace pulsim::step {

/// A controller's state, flat and serialisable (the snapshot's controller
/// block). `kind` says which controller wrote it; `v` is that
/// controller's layout (see its `save`). Empty = no controller state:
/// the resumed controller starts from its initial step.
struct ControllerState {
    /// Exact: the exact engine's committed instant (dsed::ExactResumeState::
    /// flatten; its step memory and schedule position), read by engine='dsed' only.
    enum class Kind : std::uint8_t { None = 0, Fixed = 1, Lte = 2, Exact = 3 };
    Kind kind = Kind::None;
    std::vector<Real> v;
    [[nodiscard]] bool empty() const noexcept { return kind == Kind::None; }
};

/// The fixed engine's grid point k: t0 + k·dt (one expression, as the
/// loop always wrote it, so the rounding of every grid time is unchanged).
/// `k0` offsets the counter (a resumed run counts its own steps from 0 on
/// the original grid: at(k) is grid point k0 + k, the same expression).
struct FixedClock {
    Real t0 = Real{0};
    Real dt = Real{0};
    Size k0 = 0;
    [[nodiscard]] Real at(Size k) const noexcept {
        return t0 + static_cast<Real>(k0 + k) * dt;
    }
};

/// The TR-BDF2 engine's step memory (moved from trbdf2_transient.hpp).
struct LteController {
    /// The next step's proposal (before event clamping).
    Real h = Real{0};
    /// Post-gate-edge restart memory, one slot per edge parity
    /// (0 = none yet), and the slot the current post-edge step fills.
    Real h_mem_gate[2] = {Real{0}, Real{0}};
    int pending_gate_slot = -1;
    /// SDIRK restart size per (diode, direction): slot 2·d + is_on;
    /// `diode_slot` is the slot the pending restart step fills.
    std::vector<Real> h_mem_diode;
    Size diode_slot = Size(-1);
    /// Gate edges taken before this run, mod 2: a resumed run's edge
    /// parity (which picks the `h_mem_gate` slot) continues the stopped
    /// run's instead of restarting at 0.
    Size gate_parity = 0;
    /// The trbdf2 floor-step reject gave up for the rest of the run (too many
    /// rejects in one chatter window). Saved in the parity slot's bit 1, so a
    /// snapshot without it is unchanged and every older one loads.
    bool floor_reject_off = false;
    /// The window floor rejects are counted in (run state: not saved).
    Real floor_window_t = -std::numeric_limits<Real>::infinity();
    Size floor_window_n = 0;

    /// One floor-step reject at `t` (TR-BDF2's forced-accept guard), counted in a
    /// window of `width` opened by a reject past the last window: the
    /// (limit + 1)-th within one window sets floor_reject_off, kept for the rest of
    /// the run and written by `save`. Returns whether this reject stands.
    bool take_floor_reject(Real t, Real width, Size limit) noexcept {
        if (t - floor_window_t > width) {
            floor_window_t = t;
            floor_window_n = 0;
        }
        floor_reject_off = ++floor_window_n > limit;
        return !floor_reject_off;
    }

    /// Factor on a rejected step: elementary controller with the
    /// integrator's exponent (`err_exponent`: −1/3 for TR-BDF2, order 2;
    /// −1/2 for an O(h^2) estimate such as the embedded SDIRK(2,2) one).
    [[nodiscard]] static Real reject_factor(Real err, Real exponent) noexcept {
        return std::clamp(Real{0.9} * std::pow(err, exponent), Real{0.1},
                          Real{0.9});
    }
    /// Factor on an accepted step (err floored at 1e-4: growth ≤ 5×).
    [[nodiscard]] static Real accept_factor(Real err, Real exponent) noexcept {
        const Real e_used = std::max(err, Real{1e-4});
        return std::clamp(Real{0.9} * std::pow(e_used, exponent), Real{0.2},
                          Real{5.0});
    }
    /// The TR-BDF2 driver's spelling: `sdirk` picks −1/2, else −1/3.
    [[nodiscard]] static Real reject_factor(Real err, bool sdirk) noexcept {
        return reject_factor(err, sdirk ? Real{-0.5} : Real{-1.0 / 3.0});
    }
    [[nodiscard]] static Real accept_factor(Real err, bool sdirk) noexcept {
        return accept_factor(err, sdirk ? Real{-0.5} : Real{-1.0 / 3.0});
    }

    /// Layout: [h, h_mem_gate[0], h_mem_gate[1], pending_gate_slot,
    /// diode_slot (−1 = none), gate_parity + 2·floor_reject_off, h_mem_diode...].
    [[nodiscard]] ControllerState save() const {
        ControllerState s;
        s.kind = ControllerState::Kind::Lte;
        s.v.reserve(kHead + h_mem_diode.size());
        s.v.push_back(h);
        s.v.push_back(h_mem_gate[0]);
        s.v.push_back(h_mem_gate[1]);
        s.v.push_back(static_cast<Real>(pending_gate_slot));
        s.v.push_back(diode_slot == Size(-1) ? Real{-1}
                                             : static_cast<Real>(diode_slot));
        s.v.push_back(static_cast<Real>(gate_parity + (floor_reject_off ? 2 : 0)));
        s.v.insert(s.v.end(), h_mem_diode.begin(), h_mem_diode.end());
        return s;
    }
    static constexpr Size kHead = 6;

    /// Restores what `save` wrote; refuses another controller's state or
    /// one whose slots are out of range (nothing is changed then).
    void load(const ControllerState& s) {
        const auto bad = [&](const char* why) {
            return std::invalid_argument(
                std::string("LteController::load: ") + why + " (kind "
                + std::to_string(static_cast<int>(s.kind)) + ", "
                + std::to_string(s.v.size()) + " values)");
        };
        if (s.kind != ControllerState::Kind::Lte || s.v.size() < kHead) {
            throw bad("not an LTE controller state");
        }
        for (const Real v : s.v) {
            if (!std::isfinite(v) || v < Real{-1}) throw bad("a value is not finite or below -1");
        }
        const Size n_diode = s.v.size() - kHead;
        if (!(s.v[0] > Real{0}) || s.v[3] > Real{1} || s.v[3] != std::floor(s.v[3])
            || s.v[4] != std::floor(s.v[4])
            || (s.v[4] >= Real{0} && s.v[4] >= static_cast<Real>(n_diode))
            || !(s.v[5] == Real{0} || s.v[5] == Real{1} || s.v[5] == Real{2}
                 || s.v[5] == Real{3})) {
            throw bad("a slot is out of range");
        }
        h = s.v[0];
        h_mem_gate[0] = s.v[1];
        h_mem_gate[1] = s.v[2];
        pending_gate_slot = static_cast<int>(s.v[3]);
        diode_slot = s.v[4] < Real{0} ? Size(-1) : static_cast<Size>(s.v[4]);
        gate_parity = static_cast<Size>(s.v[5]) % 2;
        floor_reject_off = s.v[5] >= Real{2};
        h_mem_diode.assign(s.v.begin() + static_cast<std::ptrdiff_t>(kHead), s.v.end());
    }
};

}  // namespace pulsim::step
