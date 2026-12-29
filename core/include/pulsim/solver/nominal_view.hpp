#pragma once

// add-variable-nominal-and-units 2.2 (design 5.2): the per-unknown nominal
// `nu` and per-residual-row nominal `rho` an engine may read
// (`ir::Circuit::nominal()` / `row_nominal()`). Empty = the undeclared path.
// Read by the fixed engine's Newton step test (5.2, run_transient.hpp).

#include "pulsim/numeric/types.hpp"

#include <cstdint>
#include <span>
#include <string_view>

namespace pulsim::solver {

struct NominalView {
    std::span<const Real> nu;    // one per unknown (state layout)
    std::span<const Real> rho;   // one per residual row
    std::span<const std::uint8_t> kind;      // per unknown: like-with-like group of the cap
    std::span<const std::string_view> unit;  // per unknown: its unit ("" unknown)
    [[nodiscard]] bool empty() const noexcept { return nu.empty(); }
};

}  // namespace pulsim::solver
