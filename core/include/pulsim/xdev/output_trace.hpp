#pragma once

// =============================================================================
// Pulsim — the per-step trace of external devices' readings (3.4)
// =============================================================================
//
// add-external-device-abi 3.4. For every external device added with
// `record=True`, one row per accepted step of a pwl / trbdf2 run: the pin
// currents (f + the committed q̇, current INTO the device), the absorbed
// power Σ v·i and the model's named outputs (`outputs_fn` with the
// committed state). Fed by `StepHooks::device_state` (after the commit), so
// no loop edit and nothing on a run without a recorded device. The row at
// the run's start is computed on request from a copy of the histories as
// they were at the first accepted step (their start cells) and the stored
// initial state.
//
// add-unified-device-interface 9.1: the same table holds, per STORED row,
// the pin currents and power of every instance of a kernel kind whose
// current needs a committed charge or rate (`q` row): nonlinear capacitor,
// Lauritzen diode, IGBT with a tail (its static i_ss plus the tail's delta,
// summed). The fixed engine's sub-sampled steps add no row
// (`StepHooks::device_state_row`). A circuit without such a device and
// without a recorded external device attaches nothing.
//
// add-probes-and-recorders 6.1 (DECISIONS #66): a linear capacitor named by
// `record_capacitors` (simulate's `record_currents=`) gets a row too: the
// companion current the integrator committed (`HistoryState` i_prev, the
// current the solve enforced, so KCL holds at the row), its power v·i. Only
// named capacitors: a run that names none reads no history per row.
//
// A trbdf2 snapshot taken on a gate edge holds the pre-edge x with the
// post-edge slots; it also carries the pre-edge device state
// (`SolverSnapshot::pre_edge_dev_state`), from which the resumed row 0 is
// read (DECISIONS #68), as the unsplit run's left-limit row at that instant.

#include "pulsim/events/step_hooks.hpp"
#include "pulsim/pwl/device_readings.hpp"
#include "pulsim/pwl/external_device_history.hpp"
#include "pulsim/pwl/stateful_histories.hpp"

#include <algorithm>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace pulsim::xdev {

class OutputTrace {
public:
    struct Dev {
        std::string name;
        std::vector<std::string> columns;
        std::size_t k = 0;          ///< index in ExternalDeviceHistory::devices()
        Index branch = -1;          ///< >= 0: a kernel kind's branch (9.1), not an external device
        std::vector<Real> rows;     ///< row-major, columns.size() per accepted step
        std::vector<Real> start;    ///< a resumed run's row 0, read from the loaded snapshot
        bool capacitor = false;     ///< a linear capacitor: its committed companion current
    };

    void attach(events::StepHooks& h) {
        h.on_device_state([this, &h](Real t, const Vector& x, const pwl::StatefulHistories& hs) {
            const pwl::HistoryState* lin = h.device_state_start_history();
            hist_ = lin != nullptr ? lin : h.run_view().history;
            if (lin != nullptr && cap_start_.empty()) {   // a snapshot on a gate edge
                for (const Index br : caps_) cap_start_.push_back(cap_row_(br, x));
            }
            on_state_(t, x, hs, h.device_state_row(), h.device_state_start());
            if (lin != nullptr) hist_ = nullptr;   // the engine's copy dies after the call
        });
        if (caps_.empty()) return;
        h.on_start([this, &h](const Vector& x0, const topology::SwitchStateMask&) {
            if (cap_start_.size() == caps_.size()) return;   // read at the resume's start
            // row 0: the history the run starts from (seeded, or the snapshot's)
            hist_ = h.run_view().history;
            cap_start_.clear();
            // a solved row 0: its voltages and the currents that close KCL there
            const Vector* r0 = h.run_view().row0;
            for (const Index br : caps_) {
                cap_start_.push_back(cap_row_(br, r0 != nullptr ? *r0 : x0, h.run_view().row0_cap));
            }
        });
    }

    /// Record the committed current of these linear capacitors (by name).
    void record_capacitors(const std::vector<std::string>& names) {
        if (graph_ == nullptr) throw std::logic_error("record_capacitors: set_circuit first");
        for (const auto& n : names) {
            Index found = -1;
            for (Index b = 0; b < graph_->num_branches(); ++b) {
                const Index br = graph_->branch(b).id;
                if (graph_->branch_name(br) == n) found = br;
            }
            if (found < 0 || !pool_->is_registered(found)
                || pool_->kind_of(found) != pwl::DevicePool::StoredKind::Capacitor) {
                throw std::invalid_argument("record_currents: '" + n
                                            + "' is not a linear capacitor of this circuit");
            }
            caps_.push_back(found);
        }
    }

    /// The kernel kinds whose pin currents need the committed charge / rate.
    [[nodiscard]] static bool kernel_kind(const pwl::DevicePool& pool, Index br) {
        using SK = pwl::DevicePool::StoredKind;
        if (!pool.is_registered(br)) return false;
        switch (pool.kind_of(br)) {
        case SK::NonlinearCapacitor:
        case SK::LauritzenDiode: return true;
        case SK::IgbtLevel1: return pool.igbt_has_tail(br);
        default: return false;
        }
    }
    [[nodiscard]] static bool wants_kernel(const topology::Graph& g, const pwl::DevicePool& pool) {
        for (Index b = 0; b < g.num_branches(); ++b) {
            if (kernel_kind(pool, g.branch(b).id)) return true;
        }
        return false;
    }
    /// Trace the kernel kinds of this circuit too (graph, pool outlive the runs).
    void set_circuit(const topology::Graph& g, const pwl::DevicePool& pool) {
        graph_ = &g;
        pool_ = &pool;
    }
    /// Hooks of its own, for a run without a recorder feed.
    [[nodiscard]] events::StepHooks& hooks() noexcept { return hooks_; }

    [[nodiscard]] const std::vector<Real>& times() const noexcept { return t_; }
    [[nodiscard]] const std::vector<Dev>& devices() const noexcept { return devs_; }
    [[nodiscard]] const Dev& device(const std::string& name) const {
        for (const auto& d : devs_) if (d.name == name) return d;
        if (!start_) {
            throw std::invalid_argument("device_output: '" + name
                                        + "': the run committed no step, so nothing was recorded");
        }
        std::string have;
        for (const auto& d : devs_) have += (have.empty() ? "" : ", ") + d.name;
        throw std::invalid_argument("device_output: '" + name + "' was not recorded (recorded: "
                                    + (have.empty() ? "none" : have)
                                    + "); add it with add_external_device(..., record=True)");
    }
    /// The readings at the run's start: x0 the stored initial state, t0 its time.
    /// A kernel kind's start: its histories seeded from x0, as the engines
    /// seed them from an initial state or a DC point (a zero start's seed
    /// is its init state); a resumed run's: the row read at its start from
    /// the histories the engine loaded from the snapshot.
    [[nodiscard]] std::vector<Real> start_row(const std::string& name, const Vector& x0,
                                              Real t0) const {
        const Dev& d = device(name);
        std::vector<Real> row(d.columns.size());
        if (d.capacitor) {
            if (cap_start_.size() != caps_.size()) {
                throw std::logic_error("device_output: the run did not start the trace");
            }
            for (std::size_t j = 0; j < caps_.size(); ++j) {
                if (caps_[j] == d.branch) row = cap_start_[j];
            }
        } else if (d.branch >= 0 && !d.start.empty()) {
            row = d.start;
        } else if (d.branch >= 0) {
            pwl::StatefulHistories h0;
            h0.init(*graph_, *pool_);
            h0.seed_from_dc_op(x0);
            kernel_row_(d, x0, h0, row.data());
        } else if (start_) {
            start_->reading(d.k, x0, t0, /*at_start=*/true, row.data());
        }
        return row;
    }

private:
    // i(from), i(to), power of a recorded capacitor: the committed i_prev
    // (`cap`: per history entry, the currents to read instead; nullptr: i_prev)
    [[nodiscard]] std::vector<Real> cap_row_(Index br, const Vector& x,
                                             const Real* cap = nullptr) const {
        if (hist_ == nullptr) throw std::logic_error("record_currents: the engine gave no history");
        const auto& es = hist_->entries();
        for (std::size_t k = 0; k < es.size(); ++k) {
            const auto& e = es[k];
            if (e.branch_id != br) continue;
            const Real v = stamping::read_node_voltage(x, e.from)
                           - stamping::read_node_voltage(x, e.to);
            const Real i = cap != nullptr ? cap[k] : e.i_prev;
            return {i, -i, v * i};
        }
        throw std::logic_error("record_currents: capacitor not in the history");
    }

    // i_pin..., power of a kernel kind's branch: the sum of its readings
    void kernel_row_(const Dev& d, const Vector& x, const pwl::StatefulHistories& hs,
                     Real* dst) const {
        const std::size_t np = d.columns.size() - 1;
        for (std::size_t c = 0; c <= np; ++c) dst[c] = 0;
        const auto add = [&](const pwl::DeviceReading& r) {
            if (r.branch_id != d.branch) return;
            for (std::size_t c = 0; c < r.n_pins && c < np; ++c) dst[c] += r.i_pin[c];
            dst[np] += r.power;
        };
        pwl::for_each_stateful_reading(hs, x, add);
        pwl::DeviceReading r;
        if (pwl::static_reading(*graph_, *pool_, x, d.branch, r)) add(r);
    }

    void on_state_(Real t, const Vector& x, const pwl::StatefulHistories& hs, bool row,
                   bool at_start) {
        const auto& ext = hs.get<pwl::ExternalDeviceHistory>();
        if (!start_) {
            start_ = ext;   // the start cells are still the run's start here
            if (graph_ != nullptr) {
                using SK = pwl::DevicePool::StoredKind;
                for (Index b = 0; b < graph_->num_branches(); ++b) {
                    const Index br = graph_->branch(b).id;
                    if (!kernel_kind(*pool_, br)) continue;
                    Dev d;
                    d.name = std::string(graph_->branch_name(br));
                    d.branch = br;
                    d.columns = {"i(from)", "i(to)"};
                    if (pool_->kind_of(br) == SK::IgbtLevel1) d.columns.emplace_back("i(gate)");
                    d.columns.emplace_back("power");
                    devs_.push_back(std::move(d));
                }
                for (const Index br : caps_) {
                    Dev d;
                    d.name = std::string(graph_->branch_name(br));
                    d.branch = br;
                    d.capacitor = true;
                    d.columns = {"i(from)", "i(to)", "power"};
                    devs_.push_back(std::move(d));
                }
            }
            const auto& ds = ext.devices();
            for (std::size_t k = 0; k < ds.size(); ++k) {
                if (!ds[k].record) continue;
                const auto& md = ds[k].inst->model().d();
                Dev d;
                d.name = ds[k].inst->device();
                d.k = k;
                for (std::uint32_t r = 0; r < md.n_pins; ++r) {
                    d.columns.push_back(std::string("i(") + md.pin_names[r] + ")");
                }
                d.columns.emplace_back("power");
                for (std::uint32_t r = 0; r < md.n_outputs; ++r) d.columns.emplace_back(md.outputs[r].name);
                devs_.push_back(std::move(d));
            }
        }
        if (at_start && t_.empty()) {   // a resume's start: the snapshot's charge
            for (auto& d : devs_) {
                if (d.branch < 0 || d.capacitor) continue;
                d.start.resize(d.columns.size());
                kernel_row_(d, x, hs, d.start.data());
            }
        }
        if (!row) return;   // a sub-sampled step or a start: not a stored row
        // a row the engine stored and then dropped (a post-edge sample a
        // later commit did not lie after, release D3): superseded
        while (!t_.empty() && t_.back() >= t) {
            t_.pop_back();
            for (auto& d : devs_) d.rows.resize(d.rows.size() - d.columns.size());
        }
        t_.push_back(t);
        for (auto& d : devs_) {
            const std::size_t w = d.columns.size();
            d.rows.resize(d.rows.size() + w);
            Real* dst = d.rows.data() + d.rows.size() - w;
            if (d.capacitor) {
                const auto r = cap_row_(d.branch, x);
                std::copy(r.begin(), r.end(), dst);
            } else if (d.branch >= 0) kernel_row_(d, x, hs, dst);
            else ext.reading(d.k, x, t, /*at_start=*/false, dst);
        }
    }

    events::StepHooks hooks_;
    std::optional<pwl::ExternalDeviceHistory> start_;
    std::vector<Real> t_;
    std::vector<Dev> devs_;
    const topology::Graph* graph_ = nullptr;
    const pwl::DevicePool* pool_ = nullptr;
    const pwl::HistoryState* hist_ = nullptr;   ///< the running engine's (valid in a callback)
    std::vector<Index> caps_;                   ///< recorded linear capacitors' branches
    std::vector<std::vector<Real>> cap_start_;  ///< their row 0 (on_start)
};

}  // namespace pulsim::xdev
