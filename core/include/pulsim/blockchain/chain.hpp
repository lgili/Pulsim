// SPDX-License-Identifier: MIT
//
// Pulsim — the compiled control graph (add-compiled-control-graph),
// built inside the existing BlockChain.
//
//   * Signals are integer slots in one flat array (`ChainContext::sig`).
//     Channel names exist only while the graph is built (`slot()`), so
//     the run loop never hashes a string.
//   * Each block records which slots it reads (and whether the read is
//     direct feedthrough) and which it writes. `compile()` orders the
//     blocks by Kahn's algorithm on the direct-feedthrough graph, ties
//     broken by insertion index, so a chain already in topological
//     order keeps its order and any insertion order gives the same
//     schedule. A strongly connected component (Tarjan) of that graph
//     is an algebraic loop: the build fails naming its blocks.
//   * Execution is two-phase: every block's `step` (its output) in
//     schedule order, then every `update` (the state transition of a
//     block whose output does not depend on its input this instant,
//     e.g. a delay).
//
// Block factories (`block_adapters.hpp` and the motor / thermal /
// switchgear / observer adapters) resolve their inputs with `in()` and
// their outputs with `out()` before building the closure, then call
// `add()`; `in()` / `out()` record the block's reads and writes.

#pragma once

#include "pulsim/ad/ad_scalar.hpp"
#include "pulsim/blockchain/blocks.hpp"
#include "pulsim/blockchain/continuous.hpp"
#include "pulsim/events/modulator.hpp"
#include "pulsim/numeric/dense.hpp"
#include "pulsim/numeric/pwm_phase.hpp"
#include "pulsim/numeric/types.hpp"
#include "pulsim/topology/graph.hpp"
#include "pulsim/topology/switch_state.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <deque>
#include <format>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <queue>
#include <stdexcept>
#include <tuple>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace pulsim::blockchain {

/// Build-time error of a control graph (algebraic loop, a slot written
/// by two blocks, an unresolved node).
struct ControlGraphBuildError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

/// The tick mode of the fixed-step run in progress on this thread (none
/// outside one). A label-time graph that a run does not drive from its queue
/// (its observer called from a function of the user's, which simulate()
/// cannot see) takes the run's control_tick, as the graphs the run drives do:
/// 'state' ticks in state time, 'label' in label time up to the run's t_end.
/// Outside any run (a graph ticked by hand) it keeps the time it was built
/// with, as in 3.1.0. update-3.0-follow-ups 13.17.
struct RunTickMode {
    bool label = false;
    Real t_end = std::numeric_limits<Real>::infinity();
};
inline const RunTickMode*& run_tick_mode() noexcept {
    static thread_local const RunTickMode* m = nullptr;
    return m;
}
/// Sets run_tick_mode() for a run's lifetime (nested runs restore the outer).
class RunTickScope {
public:
    RunTickScope(bool state, Real t_end) noexcept : mode_{!state, t_end}, prev_{run_tick_mode()} {
        run_tick_mode() = &mode_;
    }
    ~RunTickScope() { run_tick_mode() = prev_; }
    RunTickScope(const RunTickScope&) = delete;
    RunTickScope& operator=(const RunTickScope&) = delete;

private:
    RunTickMode mode_;
    const RunTickMode* prev_;
};

/// Kernel runs started on this thread (each engine's entry bumps it). A
/// chain whose continuous part was last synced in another run than the one
/// calling its observer or gate was never bound to that run's kernel.
inline std::uint64_t& run_epoch() noexcept {
    static thread_local std::uint64_t epoch = 0;
    return epoch;
}
inline void begin_run_epoch() noexcept { ++run_epoch(); }


// =============================================================================
// InputRef — how to resolve one block input
// =============================================================================

struct InputRef {
    enum class Kind { Const, Channel, Node, Time, Dt };
    Kind kind = Kind::Const;
    Real const_value = Real{0};
    std::string name;       // channel or node name (build time only)
    Index node_idx = -1;    // state-vector index of a Node
    Index slot = -1;        // signal slot of a Channel, set by BlockChain::in

    static InputRef from_const(Real v)            {
        InputRef r; r.kind = Kind::Const; r.const_value = v; return r;
    }
    static InputRef from_channel(std::string n)  {
        InputRef r; r.kind = Kind::Channel; r.name = std::move(n);
        return r;
    }
    static InputRef from_node(std::string n)     {
        InputRef r; r.kind = Kind::Node; r.name = std::move(n); return r;
    }
    static InputRef from_time()                   {
        InputRef r; r.kind = Kind::Time; return r;
    }
    static InputRef from_dt()                     {
        InputRef r; r.kind = Kind::Dt; return r;
    }
};


// =============================================================================
// ChainContext — per-evaluation shared state
// =============================================================================

struct ChainContext {
    std::vector<Real> sig;          // one slot per signal
    Real t = Real{0};
    Real dt = Real{0};
    const Vector* x = nullptr;
    // b_extra contributions keyed by state-vector index (motor and
    // thermal blocks); `make_b_extra_fn` turns them into a Vector.
    std::unordered_map<Index, Real>* b_extra = nullptr;

    /// The slot `s` (an output slot may be -1: not wired, not written).
    /// Value of slot s; 0 for "no slot" (-1, an empty channel name).
    [[nodiscard]] Real at(Index s) const noexcept {
        return s >= 0 ? sig[static_cast<Size>(s)] : Real{0};
    }
    void put(Index s, Real v) noexcept {
        if (s >= 0) sig[static_cast<Size>(s)] = v;
    }
};

[[nodiscard]] inline Real resolve(const InputRef& ref,
                                      const ChainContext& ctx) noexcept {
    switch (ref.kind) {
        case InputRef::Kind::Const:   return ref.const_value;
        case InputRef::Kind::Channel: return ctx.at(ref.slot);
        case InputRef::Kind::Node:
            if (ctx.x && ref.node_idx >= 0 &&
                  ref.node_idx < static_cast<Index>(ctx.x->size())) {
                return (*ctx.x)[ref.node_idx];
            }
            return Real{0};
        case InputRef::Kind::Time:    return ctx.t;
        case InputRef::Kind::Dt:      return ctx.dt;
    }
    return Real{0};
}


// =============================================================================
// The tick map on the AD scalar (the tick Jacobian)
// =============================================================================
//
// A block may register, next to its step, the same law evaluated on
// ad::ADRealN<1> (forward mode, one tangent direction per pass). Every
// independent quantity of a tick has a name: a block state
// "<block>.<state>", a block parameter or constant input
// "<block>.<field>", a probed state entry "x[<i>]", a signal slot
// "sig:<channel>". A pass seeds one name (or none: the discovery pass);
// BlockChain::tick_jacobian runs one pass per column. Nothing here runs
// on the plain double tick.

using AdReal = ad::ADRealN<1>;

struct AdTick {
    std::vector<AdReal> sig;
    Real t = Real{0};
    Real dt = Real{0};
    const Vector* x = nullptr;
    std::string seed;                       // "" = no tangent
    const std::string* block = nullptr;     // the block being evaluated
    // filled on every pass, in evaluation order
    std::vector<std::string> state_names;   // states read (pre-tick)
    std::vector<std::string> state_out_names;
    std::vector<AdReal> state_out;          // states written (post-tick)
    std::vector<std::string> param_names;   // parameters / constant inputs
    std::vector<Index> probes;              // state entries read

    [[nodiscard]] AdReal var(const std::string& name, Real v) const {
        return name == seed ? AdReal{v, {Real{1}}} : AdReal{v};
    }
    [[nodiscard]] std::string named(const std::string& field) const {
        return *block + "." + field;
    }
    /// A parameter of the block being evaluated.
    [[nodiscard]] AdReal param(const std::string& field, Real v) {
        param_names.push_back(named(field));
        return var(param_names.back(), v);
    }
    /// A state of the block (its value before the tick).
    [[nodiscard]] AdReal state(const std::string& field, Real v) {
        state_names.push_back(named(field));
        return var(state_names.back(), v);
    }
    /// The state's value after the tick.
    void state_after(const std::string& field, const AdReal& v) {
        state_out_names.push_back(named(field));
        state_out.push_back(v);
    }
    /// An input; a constant input is the parameter "<block>.<name>".
    [[nodiscard]] AdReal in(const InputRef& r, const std::string& name) {
        switch (r.kind) {
            case InputRef::Kind::Const:   return param(name, r.const_value);
            case InputRef::Kind::Channel:
                return r.slot >= 0 ? sig[static_cast<Size>(r.slot)] : AdReal{};
            case InputRef::Kind::Node:
                if (x && r.node_idx >= 0 && r.node_idx < static_cast<Index>(x->size())) {
                    probes.push_back(r.node_idx);
                    return var("x[" + std::to_string(r.node_idx) + "]", (*x)[r.node_idx]);
                }
                return AdReal{};
            case InputRef::Kind::Time:    return AdReal{t};
            case InputRef::Kind::Dt:      return AdReal{dt};
        }
        return AdReal{};
    }
    void put(Index s, const AdReal& v) {
        if (s >= 0) sig[static_cast<Size>(s)] = v;
    }
};

using BlockAdFn = std::function<void(AdTick&)>;

/// One comparison of a law taken on the tick (block_laws.h PL_LT ...):
/// the operands, the side taken and whether it depends on any column
/// (a comparison of constants is no kink of the map).
struct TickKink {
    std::string block, law;
    Real a = Real{0}, b = Real{0};
    bool side = false;
    bool live = false;
};

/// The Jacobian of one tick: rows = the states after the tick (in
/// evaluation order) then every signal slot ("sig:<channel>");
/// columns = the states before it, the slots, the probed state entries
/// ("x[i]"), then the requested parameters. Row-major.
struct TickJacobian {
    std::vector<std::string> rows, cols;
    std::vector<Real> values;     // the rows' values after the tick
    std::vector<Real> J;          // rows.size() x cols.size()
    std::vector<TickKink> kinks;
};

using BlockStepFn = std::function<void(ChainContext&)>;
using BlockResetFn = std::function<void()>;
/// A copy of one block's state; calling the returned closure puts the
/// copy back (snapshot / resume, a run's declared initial state).
using BlockSaveFn = std::function<std::function<void()>()>;

/// Bytes of a graph's state (the controllers' part of a pickled snapshot):
/// trivially copyable values as their bytes, a vector / deque as its size
/// and elements, a block struct holding containers through its `fields`.
/// Read back on the machine (and build) that wrote it.
namespace state_io {
struct Writer {
    std::string buf;
    void raw(const void* p, std::size_t n) {
        buf.append(static_cast<const char*>(p), n);
    }
};
struct Reader {
    std::string_view s;
    std::size_t i = 0;
    bool legacy = false;   // bytes of a 3.1.0 graph: blocks whose layout changed read the old one
    void raw(void* p, std::size_t n) {
        if (n > s.size() - i) {
            throw std::invalid_argument(
                "control graph state: truncated or from another graph");
        }
        std::memcpy(p, s.data() + i, n);
        i += n;
    }
};
template <class T>
concept HasFields = requires(T& t) { t.fields([](auto&) {}); };
template <class T>
concept HasStateLoad = requires(T& t, Reader& r) { t.state_load(r); };
template <class T> struct is_seq : std::false_type {};
template <class E> struct is_seq<std::vector<E>> : std::true_type {};
template <class E> struct is_seq<std::deque<E>> : std::true_type {};

template <class T>
void put(Writer& w, const T& v) {
    if constexpr (is_seq<T>::value) {
        const std::uint64_t n = v.size();
        w.raw(&n, sizeof n);
        for (const auto& e : v) put(w, e);
    } else if constexpr (HasFields<T>) {
        const_cast<T&>(v).fields([&w](auto& f) { put(w, f); });
    } else {
        static_assert(std::is_trivially_copyable_v<T>,
                      "a captured block state needs fields() for its containers");
        w.raw(&v, sizeof v);
    }
}
/// How many values of a captured state are no finite number (a block's stored state must
/// stay finite: BlockChain::stored_check_). Sequences and fields() are walked.
/// shortcut: a plain struct without fields() is read as doubles at double alignment, so its
/// limits at +-inf count too and an int or padding can look like one: callers compare the
/// count before and after a pass, never its value; give the struct fields() if that bites.
template <class T>
std::size_t nonfinite(const T& v) {
    std::size_t n = 0;
    if constexpr (is_seq<T>::value) {
        for (const auto& e : v) n += nonfinite(e);
    } else if constexpr (HasFields<T>) {
        const_cast<T&>(v).fields([&n](auto& f) { n += nonfinite(f); });
    } else if constexpr (std::is_floating_point_v<T>) {
        n = std::isfinite(v) ? 0 : 1;
    } else if constexpr (std::is_class_v<T>) {
        double d = 0;
        for (std::size_t o = 0; o + sizeof d <= sizeof v; o += alignof(double)) {
            std::memcpy(&d, reinterpret_cast<const char*>(&v) + o, sizeof d);
            n += std::isfinite(d) ? 0 : 1;
        }
    }
    return n;
}
template <class T>
void get(Reader& r, T& v) {
    if constexpr (is_seq<T>::value) {
        std::uint64_t n = 0;
        r.raw(&n, sizeof n);
        if (n > r.s.size()) {
            throw std::invalid_argument(
                "control graph state: truncated or from another graph");
        }
        v.resize(static_cast<std::size_t>(n));
        for (auto& e : v) get(r, e);
    } else if constexpr (HasStateLoad<T>) {
        v.state_load(r);
    } else if constexpr (HasFields<T>) {
        v.fields([&r](auto& f) { get(r, f); });
    } else {
        r.raw(&v, sizeof v);
    }
}
}  // namespace state_io


// =============================================================================
// BlockChain — the control graph
// =============================================================================

class BlockChain {
public:
    struct Read { Index slot; bool feedthrough; };

    struct Block {
        std::string name;
        std::string kind;
        BlockStepFn step;       // phase 1: compute the outputs
        BlockStepFn update;     // phase 2: state transition (may be empty)
        BlockResetFn reset;
        BlockSaveFn save;       // empty: stateless, or state not capturable
        std::function<void(state_io::Writer&)> dump;   // with save
        std::function<void(state_io::Reader&)> load;
        std::function<std::size_t()> nonfin;   // with save: state_io::nonfinite of its state
        std::vector<Read> reads;
        std::vector<Index> writes;
        int group = 0;
        std::optional<ContinuousBlockDesc> cont_desc;
    };

    BlockChain() = default;

    // ---- building -------------------------------------------------------

    /// Slot of channel `name`, allocated on first mention (reads 0
    /// until a block or `set_channel` writes it). "" → -1 (no slot).
    Index slot(const std::string& name) {
        if (name.empty()) return -1;
        auto it = slot_of_.find(name);
        if (it != slot_of_.end()) return it->second;
        const Index s = static_cast<Index>(slot_names_.size());
        slot_of_.emplace(name, s);
        slot_names_.push_back(name);
        ctx_.sig.push_back(Real{0});
        return s;
    }

    /// Resolve an input of the block being built and record the read.
    /// `feedthrough` = the block's output depends on this input in the
    /// same evaluation (an ordering edge); a delay's input is not.
    InputRef in(InputRef r, bool feedthrough = true) {
        if (r.kind == InputRef::Kind::Channel) {
            r.slot = slot(r.name);   // "" -> -1: reads 0, no edge
            if (r.slot >= 0) pending_.reads.push_back({r.slot, feedthrough});
        } else if (r.kind == InputRef::Kind::Node && r.node_idx < 0 &&
                   !r.name.empty()) {   // nameless node_idx < 0: ground
            if (!node_id_of_) {
                pending_ = Block{};   // drop this block's partial reads
                throw ControlGraphBuildError(
                    "BlockChain: node input '" + r.name + "' is not "
                    "resolved; pass a pre-resolved node index or call "
                    "bind_nodes(node_id_of) before adding the block");
            }
            r.node_idx = node_id_of_(r.name);
            if (r.node_idx < 0) {
                pending_ = Block{};
                throw ControlGraphBuildError(
                    "BlockChain: unknown node '" + r.name + "'");
            }
        }
        return r;
    }

    /// Read a channel by name inside a block being built (adapters that
    /// read channels without an InputRef).
    Index in_slot(const std::string& name, bool feedthrough = true) {
        const Index s = slot(name);
        if (s >= 0) pending_.reads.push_back({s, feedthrough});
        return s;
    }

    /// Slot an output of the block being built writes. "" → -1.
    Index out(const std::string& name) {
        const Index s = slot(name);
        if (s >= 0) pending_.writes.push_back(s);
        return s;
    }

    /// Finish the block being built. `step` writes its outputs (phase
    /// 1); `update`, when given, is its state transition (phase 2).
    void add(BlockStepFn step, BlockResetFn reset_fn = {},
             BlockStepFn update = {}) {
        Block b = std::move(pending_);
        pending_ = Block{};
        b.step = std::move(step);
        b.update = std::move(update);
        b.reset = std::move(reset_fn);
        if (b.name.empty()) b.name = "block" + std::to_string(blocks_.size());
        blocks_.push_back(std::move(b));
        compiled_ = false;
    }

    /// The block being built keeps its state in `*p...` (copyable PODs):
    /// save_state() copies them, restore_state() assigns the copies back.
    /// A block with a reset but no capture is reported by
    /// uncaptured_blocks() (its state would not reach a snapshot).
    template <class... T>
    void capture(std::shared_ptr<T>... p) {
        pending_.save = [p...]() -> std::function<void()> {
            return [p..., c = std::make_tuple(T(*p)...)]() {
                std::tie(*p...) = c;
            };
        };
        pending_.dump = [p...](state_io::Writer& w) { (state_io::put(w, *p), ...); };
        pending_.load = [p...](state_io::Reader& r) { (state_io::get(r, *p), ...); };
        pending_.nonfin = [p...]() { return (std::size_t{0} + ... + state_io::nonfinite(*p)); };
    }

    /// Names of the blocks that hold state no snapshot captures.
    [[nodiscard]] std::vector<std::string> uncaptured_blocks() const {
        std::vector<std::string> out;
        for (const auto& b : blocks_) {
            if (b.reset && !b.save) out.push_back(b.name);
        }
        return out;
    }

    /// Forget the reads and writes of a block whose build failed.
    void discard_pending() { pending_ = Block{}; }

    /// Name / kind of the most recently added block (error messages,
    /// the reorder report).
    void name_last(const std::string& name, const std::string& kind = {}) {
        if (blocks_.empty()) return;
        blocks_.back().name = name;
        if (!kind.empty()) blocks_.back().kind = kind;
    }

    /// Attach continuous-time block metadata to the block being built.
    void set_pending_continuous(ContinuousBlockDesc desc) {
        if (pending_.kind.empty() && !desc.kind_name.empty()) {
            pending_.kind = desc.kind_name;
        }
        pending_.cont_desc = std::move(desc);
    }

    /// Attach continuous-time block metadata to the block most recently added.
    void set_last_continuous(ContinuousBlockDesc desc) {
        if (blocks_.empty()) return;
        if (blocks_.back().kind.empty() && !desc.kind_name.empty()) {
            blocks_.back().kind = desc.kind_name;
        }
        blocks_.back().cont_desc = std::move(desc);
        compiled_ = false;
    }

    [[nodiscard]] static ContinuousInput to_cinput(const InputRef& r) {
        ContinuousInput ci;
        switch (r.kind) {
        case InputRef::Kind::Const:   ci.kind = ContinuousInput::Kind::Const; break;
        case InputRef::Kind::Channel: ci.kind = ContinuousInput::Kind::Channel; break;
        case InputRef::Kind::Node:    ci.kind = ContinuousInput::Kind::Node; break;
        case InputRef::Kind::Time:    ci.kind = ContinuousInput::Kind::Time; break;
        case InputRef::Kind::Dt:      ci.kind = ContinuousInput::Kind::Dt; break;
        }
        ci.const_value = r.const_value;
        ci.node_idx = r.node_idx;
        ci.slot = r.slot;
        return ci;
    }

    /// Resolver for node inputs given by name (`InputRef::from_node`).
    /// Applies to blocks added after this call.
    void bind_nodes(std::function<Index(const std::string&)> node_id_of) {
        node_id_of_ = std::move(node_id_of);
    }

    // ---- schedule -------------------------------------------------------

    /// Order the blocks; throws ControlGraphBuildError on an algebraic
    /// loop or a slot with two writers. Idempotent.
    void compile() {
        if (compiled_) return;
        const Size n = blocks_.size();
        std::vector<Index> writer(slot_names_.size(), -1);
        for (Size i = 0; i < n; ++i) {
            for (Index s : blocks_[i].writes) {
                auto& w = writer[static_cast<Size>(s)];
                if (w >= 0 && w != static_cast<Index>(i)) {
                    throw ControlGraphBuildError(
                        "control graph: signal '" + slot_names_[static_cast<Size>(s)] +
                        "' is written by two blocks, '" +
                        blocks_[static_cast<Size>(w)].name + "' and '" +
                        blocks_[i].name + "'");
                }
                w = static_cast<Index>(i);
            }
        }
        // Direct-feedthrough edges producer -> consumer.
        auto is_cont_block = [&](Size bi) {
            const int gi = blocks_[bi].group;
            return gi >= 0 && static_cast<Size>(gi) < groups_.size()
                && groups_[static_cast<Size>(gi)].continuous;
        };
        for (Size i = 0; i < n; ++i) {
            if (!is_cont_block(i)) continue;
            const auto& b = blocks_[i];
            if (!b.cont_desc || !b.cont_desc->is_supported_continuous()) {
                const std::string k = b.kind.empty()
                    ? (b.cont_desc && !b.cont_desc->kind_name.empty()
                        ? b.cont_desc->kind_name : std::string("discrete"))
                    : b.kind;
                throw ControlGraphBuildError(
                    "control graph: block '" + b.name + "' (" + k
                    + ") cannot run at a Continuous rate");
            }
        }
        std::vector<std::vector<Size>> succ(n);
        std::vector<Size> indeg(n, 0);
        reorders_.clear();
        for (Size i = 0; i < n; ++i) {
            const bool block_cont = is_cont_block(i);
            const bool cont_no_ft = block_cont && blocks_[i].cont_desc
                && !blocks_[i].cont_desc->is_direct_feedthrough();
            for (const Read& r : blocks_[i].reads) {
                if (!r.feedthrough || cont_no_ft) continue;
                const Index w = writer[static_cast<Size>(r.slot)];
                if (w < 0) continue;            // never written: reads its held value
                const auto ws = static_cast<Size>(w);
                if (ws == i) {
                    throw ControlGraphBuildError(
                        "control graph: algebraic loop: block '" +
                        blocks_[i].name + "' reads its own output '" +
                        slot_names_[static_cast<Size>(r.slot)] +
                        "' with direct feedthrough. Insert a DelayBlock "
                        "in the loop.");
                }
                succ[ws].push_back(i);
                ++indeg[i];
                if (ws > i) {
                    reorders_.push_back(
                        "'" + blocks_[i].name + "' reads '" +
                        slot_names_[static_cast<Size>(r.slot)] +
                        "' written by '" + blocks_[ws].name +
                        "', inserted after it");
                }
            }
        }
        // Kahn, smallest insertion index first.
        std::priority_queue<Size, std::vector<Size>, std::greater<>> ready;
        for (Size i = 0; i < n; ++i) if (indeg[i] == 0) ready.push(i);
        order_.clear();
        while (!ready.empty()) {
            const Size i = ready.top();
            ready.pop();
            order_.push_back(i);
            for (Size j : succ[i]) if (--indeg[j] == 0) ready.push(j);
        }
        if (order_.size() != n) {
            throw ControlGraphBuildError(loop_message(succ));
        }
        has_update_ = std::any_of(blocks_.begin(), blocks_.end(),
            [](const Block& b) { return static_cast<bool>(b.update); });
        delayed_.assign(slot_names_.size(), 0);
        for (auto& g : groups_) g.out_slots.clear();
        for (const auto& b : blocks_) {
            for (Index sl : b.writes) {
                groups_[static_cast<Size>(b.group)].out_slots.push_back(sl);
                if (b.group > 0 && !groups_[static_cast<Size>(b.group)].continuous) {
                    delayed_[static_cast<Size>(sl)] = 1;
                }
            }
        }
        pub_.resize(ctx_.sig.size(), Real{0});
        group0_used_ = std::any_of(blocks_.begin(), blocks_.end(),
            [](const Block& b) { return b.group == 0; });
        build_continuous_subgraph_();
        compiled_ = true;
        sync_duties();
    }

    /// Consumer/producer pairs whose schedule order differs from their
    /// insertion order (each a one-step delay in the insertion-order
    /// chain). Empty until compile().
    [[nodiscard]] const std::vector<std::string>& reorders() const noexcept {
        return reorders_;
    }

    /// Block names in schedule order (compiles).
    [[nodiscard]] std::vector<std::string> schedule() {
        compile();
        std::vector<std::string> out;
        for (Size i : order_) out.push_back(blocks_[i].name);
        return out;
    }

    // ---- rates (task group 4) -------------------------------------------
    //
    // Group 0 runs on every observer call with the observer's `dt` (the
    // insertion-era chains: no rate declared). Groups >= 1 are
    // Discrete{period, offset}: tick k at t0 + offset + k*period (t0 = the
    // first instant the graph sees), counted with an integer k, never an
    // accumulated time. Every group due at one instant runs in ONE pass
    // of the global schedule, so a fast group reading a slow group's
    // signal sees the value of that instant.
    //
    // compute_delay (per group): 0 = outputs reach the circuit sinks at
    // the tick; a time Td < period = at the first instant >= tick + Td;
    // one_sample = at the next tick. Only the sinks (switch masks,
    // driven sources) see the delay; blocks read the current signals.

    enum class Delay { Zero, Time, OneSample };

    struct Group {
        Real period = Real{0};
        Real offset = Real{0};
        Delay delay = Delay::Zero;
        Real delay_time = Real{0};
        bool continuous = false;
        std::uint64_t k = 0;            // next tick index
        std::uint64_t n_ticks = 0;
        Real pending_at = -std::numeric_limits<Real>::infinity();
        bool pending = false;
        Real jitter_max = Real{0};
        std::vector<Index> out_slots;   // slots its blocks write
    };

    /// Everything a run changes in the graph: block states, signals,
    /// tick grid, published values, recordings, counters. Restorable
    /// only into the chain that saved it.
    struct State {
        const BlockChain* owner = nullptr;
        std::vector<std::function<void()>> blocks;
        std::vector<Real> sig;
        std::unordered_map<Index, Real> b_extra;
        std::vector<std::vector<Real>> recordings;
        std::vector<Real> recording_times;
        std::uint64_t n_evals = 0, n_block_evals = 0, n_calls = 0;
        std::vector<Group> groups;
        std::vector<Real> pub;
        Real last_t = Real{0}, t0 = Real{0}, solver_dt = Real{0};
        std::vector<char> queued;
        Vector horizon_x;
        Real horizon_t = Real{0};
        bool has_horizon_x = false;
        std::vector<Real> continuous_flat;
    };

    [[nodiscard]] State save_state() const {
        State s;
        s.owner = this;
        for (const auto& b : blocks_) if (b.save) s.blocks.push_back(b.save());
        s.sig = ctx_.sig;
        s.b_extra = b_extra_map_;
        for (const auto& r : recordings_) s.recordings.push_back(r.history);
        s.recording_times = recording_times_;
        s.n_evals = n_evals_;
        s.n_block_evals = n_block_evals_;
        s.n_calls = n_calls_;
        s.groups = groups_;
        s.pub = pub_;
        s.last_t = last_t_;
        s.t0 = t0_;
        s.solver_dt = solver_dt_;
        s.queued = queued_;
        s.horizon_x = horizon_x_;
        s.horizon_t = horizon_t_;
        s.has_horizon_x = has_horizon_x_;
        cont_state_.serialize(s.continuous_flat);
        return s;
    }

    void restore_state(const State& s) {
        if (s.owner != this || s.groups.size() != groups_.size() ||
            s.recordings.size() != recordings_.size() ||
            s.sig.size() != ctx_.sig.size()) {
            throw std::invalid_argument(
                "BlockChain.restore_state: the state belongs to another "
                "control graph (or this one changed since it was saved)");
        }
        assign_state(s);
    }

    /// restore_state without the checks: also puts back a live copy over
    /// a graph a failed load_state left with another graph's sizes.
    void assign_state(const State& s) {
        for (const auto& r : s.blocks) r();
        ctx_.sig = s.sig;
        b_extra_map_ = s.b_extra;
        for (Size i = 0; i < recordings_.size(); ++i) {
            recordings_[i].history = s.recordings[i];
        }
        recording_times_ = s.recording_times;
        n_evals_ = s.n_evals;
        n_block_evals_ = s.n_block_evals;
        n_calls_ = s.n_calls;
        groups_ = s.groups;
        pub_ = s.pub;
        last_t_ = s.last_t;
        t0_ = s.t0;
        solver_dt_ = s.solver_dt;
        // calls made and no step inferred: they were variable-step ticks
        after_ticks_ = n_calls_ > 0 && !(solver_dt_ > Real{0});
        queued_ = s.queued;
        horizon_x_ = s.horizon_x;
        horizon_t_ = s.horizon_t;
        has_horizon_x_ = s.has_horizon_x;
        if (cont_state_.any() && !s.continuous_flat.empty()) {
            cont_state_.deserialize(s.continuous_flat);
        }
        restored_ = true;
        sync_duties();
    }

    /// `s` (a save_state() of this graph) as bytes: what a pickled
    /// snapshot carries. Read back by load_state on the same machine.
    [[nodiscard]] std::string dump_state(const State& s) {
        if (s.owner != this) {
            throw std::invalid_argument(
                "BlockChain.dump_state: the state belongs to another graph");
        }
        const State live = save_state();
        const bool was_restored = restored_;   // a dump is no restore
        restore_state(s);
        state_io::Writer w;
        try {
            io(w);
        } catch (...) {
            assign_state(live);
            restored_ = was_restored;
            throw;
        }
        restore_state(live);
        restored_ = was_restored;
        return std::move(w.buf);
    }

    /// The State that dump_state wrote (the live graph is left as it is).
    /// Throws std::invalid_argument for bytes of another graph.
    [[nodiscard]] State load_state(std::string_view bytes) {
        const State live = save_state();
        const bool was_restored = restored_;   // a load is no restore
        try {
            const auto read = [&](bool legacy) {
                state_io::Reader r{bytes, 0, legacy};
                io(r);
                if (r.i != bytes.size()) {
                    throw std::invalid_argument(
                        "control graph state: from another graph (trailing bytes)");
                }
            };
            try {
                read(false);
            } catch (const std::invalid_argument&) {
                // A SampleHold's state is (held value, t_0, k) since 3.2 and was (held value,
                // last sample time) in 3.1.0: its bytes are read as such and migrated.
                bool has_sh = false;
                for (const auto& b : blocks_) has_sh = has_sh || b.kind == "SampleHold";
                if (!has_sh) throw;
                assign_state(live);
                read(true);
            }
            State s = save_state();
            restore_state(live);
            restored_ = was_restored;
            return s;
        } catch (...) {
            assign_state(live);
            restored_ = was_restored;
            throw;
        }
    }



    /// Add a discrete group; returns its id (>= 1).
    int add_group(Real period, Real offset, int delay_kind, Real delay_time) {
        if (!(period > Real{0}) || !std::isfinite(period)) {
            throw ControlGraphBuildError(
                "control graph: a rate period must be a positive finite "
                "number of seconds (got " + std::to_string(period) + ")");
        }
        if (!(offset >= Real{0}) || !(offset < period)) {
            throw ControlGraphBuildError(
                "control graph: a rate offset must lie in [0, period)");
        }
        Group g;
        g.period = period;
        g.offset = offset;
        g.delay = delay_kind == 2 ? Delay::OneSample
                : delay_kind == 1 ? Delay::Time : Delay::Zero;
        if (g.delay == Delay::Time &&
            !(delay_time > Real{0} && delay_time < period)) {
            throw ControlGraphBuildError(
                "control graph: a compute_delay time must lie in "
                "(0, period)");
        }
        g.delay_time = delay_time;
        groups_.push_back(g);
        compiled_ = false;
        return static_cast<int>(groups_.size()) - 1;
    }

    /// Add a continuous-rate group; returns its id (>= 1).
    int add_continuous_group() {
        Group g;
        g.period = Real{0};
        g.offset = Real{0};
        g.delay = Delay::Zero;
        g.delay_time = Real{0};
        g.continuous = true;
        groups_.push_back(g);
        compiled_ = false;
        return static_cast<int>(groups_.size()) - 1;
    }

    /// Put block `i` (insertion index) in group `g`.
    void set_block_group(Size i, int g) {
        if (i >= blocks_.size() || g < 0 ||
            g >= static_cast<int>(groups_.size())) {
            throw ControlGraphBuildError("control graph: unknown block or group");
        }
        blocks_[i].group = g;
        compiled_ = false;
    }

    [[nodiscard]] bool has_rates() const noexcept {
        for (Size gi = 1; gi < groups_.size(); ++gi) {
            if (!groups_[gi].continuous) return true;
        }
        return false;
    }
    [[nodiscard]] bool has_continuous() const noexcept {
        return cont_sg_.active || std::any_of(blocks_.begin(), blocks_.end(), [this](const Block& b) {
            return b.group >= 0 && static_cast<Size>(b.group) < groups_.size()
                && groups_[static_cast<Size>(b.group)].continuous;
        });
    }
    [[nodiscard]] bool group_is_continuous(int g) const {
        return groups_.at(static_cast<Size>(g)).continuous;
    }
    [[nodiscard]] const ContinuousSubgraph& continuous_subgraph() const noexcept {
        return cont_sg_;
    }
    [[nodiscard]] ContinuousRuntimeState& continuous_state() noexcept {
        return cont_state_;
    }
    [[nodiscard]] const ContinuousRuntimeState& continuous_state() const noexcept {
        return cont_state_;
    }
    [[nodiscard]] const std::vector<Real>& signals() const noexcept {
        return ctx_.sig;
    }
    void sync_continuous_signals(Real t, const std::vector<Real>& cont_vals,
                                 bool record = false) {
        if (!cont_sg_.active) return;
        sync_epoch_ = run_epoch();
        const Size nc = std::min(cont_vals.size(), cont_sg_.cont_slot_ids.size());
        for (Size i = 0; i < nc; ++i) {
            const Index sl = cont_sg_.cont_slot_ids[i];
            if (sl >= 0 && static_cast<Size>(sl) < ctx_.sig.size()) {
                ctx_.sig[static_cast<Size>(sl)] = cont_vals[i];
                if (!std::isfinite(cont_vals[i])) [[unlikely]] watch_on_();
                if (static_cast<Size>(sl) < pub_.size()) {
                    pub_[static_cast<Size>(sl)] = cont_vals[i];
                }
            }
        }
        sync_duties();
        if (record && !recordings_.empty()) {
            recording_times_.push_back(t);
            for (auto& rec : recordings_) {
                rec.history.push_back(ctx_.sig[static_cast<Size>(rec.slot)]);
            }
        }
    }
    /// Smallest offset of the rate groups (0 without any).
    [[nodiscard]] Real min_group_offset() const noexcept {
        Real m = std::numeric_limits<Real>::infinity();
        for (Size gi = 1; gi < groups_.size(); ++gi) {
            if (groups_[gi].continuous) continue;
            m = std::min(m, groups_[gi].offset);
        }
        return std::isfinite(m) ? m : Real{0};
    }
    [[nodiscard]] Size n_groups() const noexcept { return groups_.size(); }
    [[nodiscard]] Real group_period(int g) const {
        return groups_.at(static_cast<Size>(g)).period;
    }
    [[nodiscard]] Real group_offset(int g) const {
        return groups_.at(static_cast<Size>(g)).offset;
    }
    /// Ticks delivered per group (index 0: evaluations of group 0).
    [[nodiscard]] std::vector<std::uint64_t> tick_counts() const {
        std::vector<std::uint64_t> c;
        for (const auto& g : groups_) c.push_back(g.n_ticks);
        return c;
    }
    /// The instant of the next tick due (any rate group), on the graph's
    /// own grid t0 + offset + k*period; infinity without rate groups.
    [[nodiscard]] Real next_due() const noexcept {
        Real best = std::numeric_limits<Real>::infinity();
        for (Size gi = 1; gi < groups_.size(); ++gi) {
            const auto& g = groups_[gi];
            if (g.continuous) continue;
            best = std::min(best, t0_ + g.offset +
                                      static_cast<Real>(g.k) * g.period);
        }
        return best;
    }
    /// Each rate group's next tick instant (group order, group 0 left out).
    [[nodiscard]] std::vector<Real> next_due_per_group() const {
        std::vector<Real> out;
        for (Size gi = 1; gi < groups_.size(); ++gi) {
            const auto& g = groups_[gi];
            if (g.continuous) continue;
            out.push_back(t0_ + g.offset + static_cast<Real>(g.k) * g.period);
        }
        return out;
    }
    [[nodiscard]] Size n_calls() const noexcept { return n_calls_; }
    [[nodiscard]] Real tick_jitter_max() const noexcept {
        Real j = Real{0};
        for (const auto& g : groups_) j = std::max(j, g.jitter_max);
        return j;
    }

    /// A circuit consumer of slot `s` the chain does not hold itself (a gate built on
    /// its signals): `what` names it in a refusal ("the gate of switch index 2").
    void note_consumer(Index s, std::string what) {
        if (s < 0) return;
        for (const auto& c : consumers_) if (c.slot == s && c.what == what) return;
        consumers_.push_back({s, std::move(what)});
    }
    /// The binding's `get` made WHILE A PYTHON SWITCH FUNCTION RUNS: the value decides a
    /// gate, so the channel counts as used until reset() and a non-finite value is refused
    /// here. (A `get` from a step observer, after the run or at top level is monitoring:
    /// the binding reads get_channel, which never refuses and marks nothing.)
    [[nodiscard]] Real gate_read(const std::string& name) {
        const Index s = find_slot(name);
        note_read(s);
        const Real v = get_channel(name);
        if (!std::isfinite(v)) [[unlikely]] {
            std::string blk;
            for (const auto& b : blocks_)
                for (const Index o : b.writes) if (o == s) blk = b.name;
            throw events::NonFiniteControlError(name, blk, ctx_.t, v, "value",
                                                "a Python switch function that reads it (get('" + name + "'))");
        }
        return v;
    }
    /// A Python switch function read slot `s` (gate_read): the channel counts as used
    /// until reset().
    void note_read(Index s) {
        if (s < 0) return;
        const auto k = static_cast<Size>(s);
        if (py_read_.size() <= k) py_read_.resize(k + 1, 0);
        if (!py_read_[k]) {
            py_read_[k] = 1;
            ++n_py_read_;
        }
    }
    /// Called once per run with the note of the first non-finite value on a channel
    /// that reaches no circuit consumer (the binding warns); the note stays readable.
    void set_note_handler(std::function<void(const std::string&)> f) { note_fn_ = std::move(f); }
    [[nodiscard]] const std::string& nonfinite_note() const noexcept { return nonfinite_note_; }

    /// A controlled source driven by signal `name`: b_extra[row] +=
    /// gain * value (the value the sinks see, after compute_delay).
    void add_source_sink(const std::string& name, Index row, Real gain) {
        sinks_.push_back({slot(name), row, gain});
        compiled_ = false;
    }

    /// Fixed-step observer protocol: the kernel calls (t_start, x0)
    /// once, then (t_n, x_{n-1}) before step n. The graph reads the
    /// state at its own instant t_n - dt, so a tick at tau sees x(tau).
    void observe_fixed_step(Real t, const Vector& x, Real dt_group0) {
        rearm_if_restarted(t);
        // A label-time graph a run does not drive from its queue (called by a function
        // of the user's) takes that run's control_tick (run_tick_mode): under 'state' a
        // tick at tau reads x(tau), under 'label' it stops at the run's t_end, as the
        // graph the run drives does (bind_pi_to_switch's observer inside a lambda read
        // x(tau - dt) under 'state', 201 ticks against 200, duty 1.1e-4 apart; and with
        // label time dropped for every such graph, 1.9e-4 apart under 'label'). Ticked
        // by hand outside a run it keeps its own time. update-3.0-follow-ups 13.17.
        bool label = label_time_;
        pass_t_end_ = t_end_;
        if (label_time_ && !queue_driven_) {
            if (const RunTickMode* m = run_tick_mode()) {
                label = m->label;
                if (label && !(t_end_ < std::numeric_limits<Real>::infinity())) pass_t_end_ = m->t_end;
            }
        }
        Real tx = t;
        if (n_calls_ == 0) {
            t0_ = t;
        } else {
            // dt is inferred from two consecutive fixed-step calls: after a
            // variable-step run (observe_tick) the gap to its last tick is not
            // the step, so the first fixed call only re-arms the inference
            if (n_calls_ == 1 || !(solver_dt_ > Real{0})) [[unlikely]] {
                if (after_ticks_) {
                    after_ticks_ = false;
                } else {
                    if (!(solver_dt_ > Real{0})) {
                        solver_dt_ = t - last_t_;
                        // the difference of two times rounded at |t|: a Rate(dt) read
                        // dt + 2.2e-16 at t = 1 s and was refused as shorter than it
                        solver_dt_err_ = Real{4} * std::numeric_limits<Real>::epsilon()
                                         * std::max(std::abs(t), std::abs(last_t_));
                    }
                    check_periods();
                }
            }
            // Label time: the tick runs at the call's label t_n with the
            // state x_{n-1} (the closed-loop helpers' protocol).
            if (!label) tx = t - solver_dt_;
        }
        // A resume at the label of the last run's last call (whose tick the
        // horizon left out) serves it with that call's state, as the run
        // that did not stop there did (not with the resumed state).
        const Vector* xp = &x;
        if (has_horizon_x_ && n_calls_ > 0 && t == horizon_t_ && t == last_t_) {
            xp = &horizon_x_;
        }
        // The kernel primes a resumed run at t_start, the label the saved
        // run's last call already evaluated group 0 at: run its ticks only.
        const bool served = restored_ && n_calls_ > 0 && t == last_t_;
        restored_ = false;
        has_horizon_x_ = false;
        stash_ = false;
        last_t_ = t;
        ++n_calls_;
        fixed_label_pass_ = label;
        fixed_queue_pass_ = queue_driven_;
        run_pass(tx, xp, dt_group0, /*every_call=*/group0_used_ && !served,
                 /*record_t=*/has_rates() ? tx : t);
        fixed_label_pass_ = false;
        fixed_queue_pass_ = false;
        if (stash_) {        // the last call of a run: keep what it saw
            if (xp != &horizon_x_) horizon_x_ = *xp;
            horizon_t_ = t;
            has_horizon_x_ = true;
        }
    }

    /// Queue-driven ticks on the fixed engine (control_tick='state'): the
    /// kernel's event queue decides when a rate group ticks; its tick
    /// source calls mark_queued(g) and the graph's next fixed-step
    /// observer call (the same kernel call, after the ticks) runs every
    /// marked group in one pass. The graph keeps its own grid for the
    /// tick instants, its jumps and the snapshot.
    void set_queue_driven(bool on) {
        queue_driven_ = on;
        queued_.assign(groups_.size(), 0);
    }
    [[nodiscard]] bool queue_driven() const noexcept { return queue_driven_; }
    /// Forget the tick a horizon left out and the resume mark (a run that is
    /// not a resume of the snapshot that holds them starts without them).
    void drop_horizon_state() noexcept { has_horizon_x_ = false; restored_ = false; }
    [[nodiscard]] Real last_call_t() const noexcept { return last_t_; }
    /// The grid's t0 (set by the first call) and group g's next tick index:
    /// a queue source registered for g ticks at t0 + offset + k*period.
    [[nodiscard]] Real grid_t0() const noexcept { return t0_; }
    [[nodiscard]] std::uint64_t group_next_k(int g) const {
        return groups_.at(static_cast<Size>(g)).k;
    }
    /// `k`: the queue's index of the tick (TickInfo::k), which becomes the
    /// group's own (one source of truth: a catch-up after a forward gap
    /// keeps the graph's index on the queue's; design D11 4.).
    void mark_queued(int g, std::uint64_t k) {
        if (queued_.size() != groups_.size()) queued_.assign(groups_.size(), 0);
        queued_.at(static_cast<Size>(g)) = 1;
        groups_[static_cast<Size>(g)].k = k;
    }

    /// Label-time mode (the protocol of the closed-loop helpers and C
    /// blocks before they became graphs): on the fixed engine a tick due
    /// at tau runs at the first call whose label t_n >= tau - 1e-9*dt,
    /// with that call's state x_{n-1}, and its output drives step n
    /// (from t_{n-1}). Ticks at or after the horizon are not delivered.
    /// Declares no jumps (next_jump_after = inf), as the helpers did not.
    void set_label_time(bool on) noexcept { label_time_ = on; }
    [[nodiscard]] bool label_time() const noexcept { return label_time_; }
    void set_horizon(Real t_end) noexcept { t_end_ = t_end; }

    /// Set signal `name` and what its circuit sinks see before the first
    /// tick (a rate group's published value). Call after compile().
    void set_output(const std::string& name, Real value) {
        const Index s = slot(name);
        ctx_.put(s, value);
        if (!std::isfinite(value)) watch_on_();
        if (s >= 0 && static_cast<Size>(s) < pub_.size()) {
            pub_[static_cast<Size>(s)] = value;
        }
        sync_duties();
    }

    /// Exact protocol (the variable-step engine lands a step on every
    /// tick and calls here with the state at the tick).
    void observe_tick(Real t, const Vector& x) {
        rearm_if_restarted(t);
        // The first tick is the earliest group's tick 0, at t0 + its
        // offset (the kernel schedules t0 + offset + k*period).
        if (n_calls_ == 0) t0_ = t - min_group_offset();
        after_ticks_ = true;   // a later fixed-step run infers its own step
        if (!dt_given_) solver_dt_ = Real{0};
        restored_ = false;
        last_t_ = t;
        ++n_calls_;
        run_pass(t, &x, Real{0}, /*every_call=*/false, t);
    }

    void set_solver_dt(Real dt) {
        solver_dt_ = dt;
        solver_dt_err_ = Real{0};
        dt_given_ = dt > Real{0};
        check_periods();
    }

    /// A rate group ticks at most once per solver step: a period below
    /// the fixed step would feed its blocks dt = period while they run
    /// once per step (integrators at the wrong rate, unbounded lateness).
    void check_periods() const {
        if (!(solver_dt_ > Real{0})) return;
        for (Size gi = 1; gi < groups_.size(); ++gi) {
            if (groups_[gi].continuous) continue;
            if (groups_[gi].period < solver_dt_ * (Real{1} - Real{1e-9}) - solver_dt_err_) {
                throw ControlGraphBuildError(std::format(
                    "control graph: a Rate period ({:.9g} s) is shorter than the fixed "
                    "solver step ({:.9g} s); a group ticks at most once per step. Use a "
                    "period >= dt, or a smaller dt.", groups_[gi].period, solver_dt_));
            }
        }
    }

    /// The first instant strictly after `t` at which a published value
    /// (what the sinks read) may change: every group's publication
    /// instant, moved to the solver step it is served at on the fixed
    /// grid. The fixed engine restarts on it with discontinuity_restart
    /// (a trapezoidal step across a ZOH jump smears it: O(dt)).
    [[nodiscard]] Real next_jump_after(Real t) const {
        Real best = std::numeric_limits<Real>::infinity();
        if (label_time_) return best;   // the helpers declared none
        const Real h = solver_dt_;
        for (Size gi = 1; gi < groups_.size(); ++gi) {
            const auto& g = groups_[gi];
            if (g.continuous) continue;
            const Real lag = g.delay == Delay::Time ? g.delay_time : Real{0};
            const Real base = t0_ + g.offset + lag;
            auto served = [&](Real p) {
                if (!(h > Real{0})) return p;
                const Real n = std::ceil((p - tick_tol(g) - t0_) / h - Real{1e-9});
                return t0_ + std::max(n, Real{0}) * h;
            };
            const Real back = t - base - (h > Real{0} ? h : Real{0});
            Real k = std::max(Real{0}, std::floor(back / g.period));
            for (int it = 0; it < 64; ++it, k += Real{1}) {
                const Real s = served(base + k * g.period);
                if (s > t) { best = std::min(best, s); break; }
            }
        }
        return best;
    }

    /// A reused observer (a second simulate()): time went back, so the
    /// tick grid restarts at the new t_start. Block state carries over,
    /// as it always did; reset() clears it.
    void rearm_if_restarted(Real t) {
        if (n_calls_ == 0 || !(t < last_t_)) return;
        n_calls_ = 0;
        nonfinite_note_.clear();   // the unused-channel note is told once per RUN
        after_ticks_ = false;
        if (!dt_given_) solver_dt_ = Real{0};
        for (auto& g : groups_) { g.k = 0; g.pending = false; }
        // queued_ is kept: a queue-driven group's tick at the new t_start
        // was marked by this very call (a run's guard clears stale marks)
        has_horizon_x_ = false;
    }

    // ---- running --------------------------------------------------------

    /// Reset all block states, zero the signals, clear b_extra and the
    /// recorded histories.
    void reset() {
        for (auto& b : blocks_) if (b.reset) b.reset();
        std::fill(ctx_.sig.begin(), ctx_.sig.end(), Real{0});
        nonfinite_note_.clear();
        py_read_.clear();
        n_py_read_ = 0;
        watch_ = false;
        b_extra_map_.clear();
        clear_recordings();
        n_evals_ = 0;
        n_block_evals_ = 0;
        for (auto& g : groups_) {
            g.k = 0; g.n_ticks = 0; g.pending = false; g.jitter_max = Real{0};
        }
        std::fill(pub_.begin(), pub_.end(), Real{0});
        n_calls_ = 0;
        after_ticks_ = false;
        if (!dt_given_) solver_dt_ = Real{0};
        std::fill(queued_.begin(), queued_.end(), 0);
        has_horizon_x_ = false;
        cont_state_.init(cont_sg_.active ? &cont_sg_ : nullptr);
        sync_duties();
    }

    /// Evaluate the graph once at (t, x) with block step `dt`.
    void step(Real t, const Vector* x, Real dt) {
        compile();
        last_t_ = t;   // what a resume's prime compares (make_step_observer)
        ctx_.t = t;
        ctx_.dt = dt;
        ctx_.x = x;
        ctx_.b_extra = &b_extra_map_;
        for (Size i : order_) step_checked_(i);
        if (has_update_) {
            for (Size i : order_) {
                if (blocks_[i].update) blocks_[i].update(ctx_);
            }
        }
        if (watch_) [[unlikely]] stored_check_();
        ++n_evals_;
        n_block_evals_ += static_cast<std::uint64_t>(order_.size());
        sync_duties();
        if (!recordings_.empty()) {
            recording_times_.push_back(t);
            for (auto& rec : recordings_) {
                rec.history.push_back(ctx_.sig[static_cast<Size>(rec.slot)]);
            }
        }
    }

    /// The AD law of the most recently added block (see AdTick).
    void set_last_ad(BlockAdFn f) {
        if (blocks_.empty()) return;
        ad_fns_.resize(blocks_.size());
        ad_fns_.back() = std::move(f);
    }

    /// The exact Jacobian of one tick of rate group `g` at (t, x) from the
    /// state the graph holds now (TickJacobian); `params` are names of
    /// block parameters or constant inputs ("<block>.<field>"). Every
    /// block of the group must have an AD law, and the group a zero
    /// compute delay (its sinks see this tick's signals). `commit` then
    /// runs the group's own (double) tick at (t, x) — the blocks and the
    /// publication a queue tick runs, without counters or recordings —
    /// and checks that the AD pass computed the same values bit for bit.
    TickJacobian tick_jacobian(int g, Real t, const Vector& x,
                               const std::vector<std::string>& params,
                               bool commit) {
        compile();
        if (g < 1 || static_cast<Size>(g) >= groups_.size()) {
            throw std::invalid_argument("tick_jacobian: no rate group " + std::to_string(g));
        }
        if (groups_[static_cast<Size>(g)].delay != Delay::Zero) {
            throw std::invalid_argument(
                "tick_jacobian: rate group " + std::to_string(g) + " has a compute "
                "delay; its sinks see an earlier tick's signals (not derived)");
        }
        ad_fns_.resize(blocks_.size());
        std::vector<Size> run;
        for (Size i : order_) {
            if (blocks_[i].group != g) continue;
            if (!ad_fns_[i]) {
                throw std::invalid_argument(
                    "tick_jacobian: block '" + blocks_[i].name + "' (" +
                    (blocks_[i].kind.empty() ? std::string("?") : blocks_[i].kind) +
                    ") has no derivative of its law");
            }
            run.push_back(i);
        }
        const Real dt = groups_[static_cast<Size>(g)].period;
        const Size ns = ctx_.sig.size();
        TickJacobian res;
        struct Sink final : pl_kink_sink<AdReal> {
            std::vector<TickKink>* out = nullptr;
            const std::string* block = nullptr;
            bool first = true;
            Size k = 0;
            void note(const AdReal& a, const AdReal& b, bool side, const char* law) override {
                const bool live = a.deriv(0) != b.deriv(0);
                if (first) {
                    out->push_back(TickKink{*block, law, a.value(), b.value(), side, live});
                } else if (k < out->size()) {
                    (*out)[k].live = (*out)[k].live || live;
                }
                ++k;
            }
        } sink;
        sink.out = &res.kinks;
        struct Install {
            pl_kink_sink<AdReal>* old;
            explicit Install(pl_kink_sink<AdReal>* s) : old(pl_kink_sink<AdReal>::current()) {
                pl_kink_sink<AdReal>::current() = s;
            }
            ~Install() { pl_kink_sink<AdReal>::current() = old; }
            Install(const Install&) = delete;
            Install& operator=(const Install&) = delete;
        } install(&sink);
        auto pass = [&](const std::string& seed) {
            AdTick c;
            c.seed = seed;
            c.sig.resize(ns);
            for (Size s = 0; s < ns; ++s) c.sig[s] = c.var("sig:" + slot_names_[s], ctx_.sig[s]);
            c.t = t;
            c.dt = dt;
            c.x = &x;
            sink.k = 0;
            for (Size i : run) {
                c.block = &blocks_[i].name;
                sink.block = c.block;
                ad_fns_[i](c);
            }
            sink.first = false;
            return c;
        };
        const AdTick d = pass(std::string{});   // discovery: names, values
        for (const auto& n : d.state_names) res.cols.push_back(n);
        for (Size s = 0; s < ns; ++s) res.cols.push_back("sig:" + slot_names_[s]);
        for (Index p : d.probes) {
            const std::string n = "x[" + std::to_string(p) + "]";
            if (std::find(res.cols.begin(), res.cols.end(), n) == res.cols.end()) res.cols.push_back(n);
        }
        for (const auto& p : params) {
            if (std::find(d.param_names.begin(), d.param_names.end(), p) == d.param_names.end()) {
                std::string have;
                for (const auto& q : d.param_names) have += (have.empty() ? "" : ", ") + q;
                throw std::invalid_argument("tick_jacobian: '" + p + "' is not a parameter or "
                                            "constant input of rate group " + std::to_string(g) +
                                            " (have: " + have + ")");
            }
            res.cols.push_back(p);
        }
        res.rows = d.state_out_names;
        for (Size s = 0; s < ns; ++s) res.rows.push_back("sig:" + slot_names_[s]);
        const Size nr = res.rows.size(), nc = res.cols.size(), nso = d.state_out.size();
        for (const auto& v : d.state_out) res.values.push_back(v.value());
        for (Size s = 0; s < ns; ++s) res.values.push_back(d.sig[s].value());
        res.J.assign(nr * nc, Real{0});
        for (Size j = 0; j < nc; ++j) {
            const AdTick c = pass(res.cols[j]);
            for (Size r = 0; r < nso; ++r) res.J[r * nc + j] = c.state_out[r].deriv(0);
            for (Size s = 0; s < ns; ++s) res.J[(nso + s) * nc + j] = c.sig[s].deriv(0);
        }
        if (commit) {
            ctx_.t = t;
            ctx_.dt = dt;
            ctx_.x = &x;
            ctx_.b_extra = &b_extra_map_;
            for (Size i : run) step_checked_(i);
            for (Size i : run) {
                if (blocks_[i].update) blocks_[i].update(ctx_);
            }
            if (watch_) [[unlikely]] stored_check_();
            publish(groups_[static_cast<Size>(g)]);
            sync_duties();
            for (Size s = 0; s < ns; ++s) {
                const Real a = d.sig[s].value(), b = ctx_.sig[s];
                if (!(a == b || (std::isnan(a) && std::isnan(b)))) {
                    throw std::logic_error("tick_jacobian: the AD law of signal '" +
                                           slot_names_[s] + "' differs from the tick's");
                }
            }
        }
        return res;
    }

    [[nodiscard]] std::uint64_t n_evals() const noexcept { return n_evals_; }
    [[nodiscard]] std::uint64_t n_block_evals() const noexcept {
        return n_block_evals_;
    }

    // ---- recording ------------------------------------------------------

    void record_channel(const std::string& name, std::size_t reserve_n = 0) {
        const Index s = slot(name);
        if (s < 0) return;   // "" names no channel
        for (auto& rec : recordings_) {
            if (rec.slot == s) return;
        }
        recordings_.push_back({s, {}});
        if (reserve_n > 0) recordings_.back().history.reserve(reserve_n);
    }

    [[nodiscard]] const std::vector<Real>& get_channel_history(
        const std::string& name) const {
        static const std::vector<Real> empty{};
        auto it = slot_of_.find(name);
        if (it == slot_of_.end()) return empty;
        for (const auto& rec : recordings_) {
            if (rec.slot == it->second) return rec.history;
        }
        return empty;
    }

    [[nodiscard]] const std::vector<Real>& get_recording_times() const noexcept {
        return recording_times_;
    }

    void clear_recordings() noexcept {
        for (auto& rec : recordings_) rec.history.clear();
        recording_times_.clear();
    }

    // ---- sinks ----------------------------------------------------------

    [[nodiscard]] Vector get_b_extra(Size state_size) const {
        Vector result = Vector::Zero(static_cast<Index>(state_size));
        for (auto& [idx, value] : b_extra_map_) {
            if (idx >= 0 && idx < static_cast<Index>(state_size)) {
                result[idx] = value;
            }
        }
        for (const auto& k : sinks_) {
            if (cont_sg_.find_cont_slot(k.slot) >= 0) continue;
            if (k.row >= 0 && k.row < static_cast<Index>(state_size)) {
                result[k.row] += k.gain * sink_value(k.slot);
            }
        }
        return result;
    }

    [[nodiscard]] std::function<Vector(Real)>
    make_b_extra_fn(Size state_size) {
        return [this, state_size](Real /*t*/) {
            return this->get_b_extra(state_size);
        };
    }

    /// Latest value of a channel (0 for a name never mentioned).
    /// Slot of `name`, or -1 if nothing reads or writes it.
    [[nodiscard]] Index find_slot(const std::string& name) const {
        auto it = slot_of_.find(name);
        return it == slot_of_.end() ? Index{-1} : it->second;
    }

    [[nodiscard]] Real get_channel(const std::string& name) const {
        auto it = slot_of_.find(name);
        return it == slot_of_.end() ? Real{0}
                                    : ctx_.sig[static_cast<Size>(it->second)];
    }

    void set_channel(const std::string& name, Real value) {
        ctx_.put(slot(name), value);   // "" -> no-op
        if (!std::isfinite(value)) watch_on_();
        sync_duties();
    }

    /// A duty register holding what slot `s`'s sinks see, kept current
    /// by every call that can change it (Immediate latch). The chain owns
    /// it; a CarrierPwm built on it must not outlive the chain.
    [[nodiscard]] const events::DutyRegister* duty_register(Index s) {
        duties_.push_back({s, events::DutyRegister{sink_value(s)}});
        return &duties_.back().second;
    }

    /// A gate read a value that is no number on slot `s` (set from outside the blocks).
    [[noreturn]] void refuse_gate(Index s, Index idx, Real t, Real v) const {
        throw events::NonFiniteControlError(
            s >= 0 ? slot_names_[static_cast<Size>(s)] : std::string{}, "", t, v,
            "gate signal of switch index " + std::to_string(idx));
    }

    /// Value of slot `s` (sinks resolved to a slot at build time).
    [[nodiscard]] Real signal(Index s) const noexcept {
        return ctx_.at(s);
    }

    /// What a circuit sink sees: a rate group's output after its
    /// compute_delay; any other slot as it is.
    [[nodiscard]] Real sink_value(Index s) const noexcept {
        if (s < 0) return Real{0};
        const auto u = static_cast<Size>(s);
        return (u < delayed_.size() && delayed_[u]) ? pub_[u] : ctx_.sig[u];
    }

    [[nodiscard]] std::size_t size() const noexcept { return blocks_.size(); }
    [[nodiscard]] const std::vector<Block>& blocks() const noexcept {
        return blocks_;
    }
    [[nodiscard]] const std::vector<std::string>& slot_names() const noexcept {
        return slot_names_;
    }

    /// The `step_observer` the kernel's run_transient expects: one
    /// evaluation per call. The chain must outlive the simulation.
    [[nodiscard]] std::function<void(Real, const Vector&)>
    make_step_observer(Real dt) {
        compile();
        if (has_rates()) {
            return [this, dt](Real t, const Vector& x) {
                this->require_continuous_bound(t);
                this->observe_fixed_step(t, x, dt);
            };
        }
        if (has_continuous()) {
            return [this](Real t, const Vector& /*x*/) {
                this->require_continuous_bound(t);
                this->last_t_ = t;
                ++this->n_calls_;
            };
        }
        return [this, dt](Real t, const Vector& x) {
            if (restored_) [[unlikely]] {
                // A resumed run's prime at t_start: the saved run's last call
                // already evaluated this label (once, as the unsplit run did).
                restored_ = false;
                if (n_evals_ > 0 && t == last_t_) return;
            }
            this->step(t, &x, dt);
        };
    }

    /// The tick callback for the variable-step engine (one per group;
    /// any of them runs every group due at that instant).
    [[nodiscard]] std::function<void(Real, const Vector&)> make_tick_observer() {
        compile();
        return [this](Real t, const Vector& x) {
            this->require_continuous_bound(t);
            this->observe_tick(t, x);
        };
    }

    /// Throw when this run calls the chain (observer, tick or gate) after
    /// its first instant while the kernel never synced its continuous
    /// part: the chain reached simulate() wrapped (a lambda, a Monitor) or
    /// as a gate alone, and its continuous states would stay frozen.
    void require_continuous_bound(Real t) {
        if (!cont_sg_.active) return;
        const std::uint64_t e = run_epoch();
        if (sync_epoch_ == e) return;
        if (seen_epoch_ != e) { seen_epoch_ = e; seen_t_ = t; return; }
        if (t > seen_t_) {
            throw ControlGraphBuildError(
                "control graph with Continuous blocks: this run calls its "
                "observer or gate but never bound its continuous part, so "
                "its integrators would not move (the chain reached "
                "simulate() wrapped, e.g. in a lambda or a Monitor, or only "
                "its gate was passed). Pass the chain's own "
                "make_step_observer() result as step_observer=, unwrapped "
                "and without controller_period.");
        }
    }

private:
    static constexpr std::uint64_t kStateMagic = 0x5053474300000001ULL;

    // One walk for both directions (Writer: put, Reader: get + checks).
    template <class IO>
    void io(IO& a) {
        constexpr bool rd = std::is_same_v<IO, state_io::Reader>;
        auto x = [&a](auto& v) {
            if constexpr (std::is_same_v<IO, state_io::Reader>) {
                state_io::get(a, v);
            } else {
                state_io::put(a, v);
            }
        };
        auto same = [](bool ok) {
            if (!ok) {
                throw std::invalid_argument(
                    "control graph state: written by another graph (its "
                    "blocks, channels or rate groups differ)");
            }
        };
        std::uint64_t magic = kStateMagic;
        x(magic);
        same(magic == kStateMagic);
        std::uint64_t n = blocks_.size();
        x(n);
        same(n == blocks_.size());
        for (auto& b : blocks_) {
            std::vector<char> name(b.name.begin(), b.name.end());
            x(name);
            same(std::string(name.begin(), name.end()) == b.name);
            if constexpr (rd) { if (b.load) b.load(a); }
            else { if (b.dump) b.dump(a); }
        }
        const Size n_sig = ctx_.sig.size();
        x(ctx_.sig);
        same(ctx_.sig.size() == n_sig);
        std::vector<Index> bk;
        std::vector<Real> bv;
        for (const auto& [k, v] : b_extra_map_) { bk.push_back(k); bv.push_back(v); }
        x(bk);
        x(bv);
        same(bk.size() == bv.size());
        if constexpr (rd) {
            b_extra_map_.clear();
            for (Size i = 0; i < bk.size(); ++i) b_extra_map_[bk[i]] = bv[i];
        }
        n = recordings_.size();
        x(n);
        same(n == recordings_.size());
        for (auto& rec : recordings_) x(rec.history);
        x(recording_times_);
        x(n_evals_);
        x(n_block_evals_);
        x(n_calls_);
        n = groups_.size();
        x(n);
        same(n == groups_.size());
        for (auto& g : groups_) {
            x(g.k);
            x(g.n_ticks);
            x(g.pending_at);
            x(g.pending);
            x(g.jitter_max);
        }
        const Size n_pub = pub_.size();
        x(pub_);
        same(pub_.size() == n_pub);
        x(last_t_);
        x(t0_);
        x(solver_dt_);
        x(queued_);
        x(horizon_t_);
        x(has_horizon_x_);
        std::vector<Real> hx(horizon_x_.data(), horizon_x_.data() + horizon_x_.size());
        x(hx);
        if constexpr (rd) {
            horizon_x_ = Vector::Map(hx.data(), static_cast<Index>(hx.size()));
            if (cont_sg_.active) {
                std::vector<Real> cf;
                x(cf);
                cont_state_.deserialize(cf);
            }
            sync_duties();
        } else {
            if (cont_sg_.active) {
                std::vector<Real> cf;
                cont_state_.serialize(cf);
                x(cf);
            }
        }
    }

    [[nodiscard]] static Real tick_tol(const Group& g) noexcept {
        return Real{1e-9} * g.period;
    }

    /// Block i's step. A value it writes that is no finite number (NaN, +-inf) is
    /// refused where it is USED: when its channel reaches a circuit consumer (a gate,
    /// a PWM duty, a controlled source), directly or through the blocks that read it
    /// (a comparator or a clamp would turn it into a finite wrong value), naming the
    /// channel, the block, t and what it drives. A channel that reaches none (a
    /// monitoring quantity, 0/0 at t = 0, also through blocks whose outputs reach
    /// none) is noted once per run and the run goes on.
    /// A block refusing its own state (a PI integrator) is judged by its outputs.
    void step_checked_(Size i) {
        try {
            blocks_[i].step(ctx_);
        } catch (const events::NonFiniteControlError& e) {
            if (!e.block.empty()) throw;
            nonfinite_(i, Index{-1}, e.value, e.detail);
        }
        for (const Index s : blocks_[i].writes) {
            if (s < 0) continue;
            const Real v = ctx_.sig[static_cast<Size>(s)];
            if (!std::isfinite(v)) [[unlikely]] nonfinite_(i, s, v, "output");
        }
    }

    /// Per slot, 1 + the index in live_what_ of a circuit consumer it reaches (0: none).
    /// Rebuilt when the graph or its consumers changed; only a non-finite value asks.
    void live_slots_() {
        const std::array<Size, 6> sig{blocks_.size(), duties_.size(), sinks_.size(),
                                      consumers_.size(), slot_names_.size(), n_py_read_};
        if (sig == live_sig_ && live_.size() == slot_names_.size()) return;
        live_sig_ = sig;
        live_.assign(slot_names_.size(), Size{0});
        live_what_.clear();
        inf_from_.assign(slot_names_.size(), Size{0});
        const auto mark = [&](Index s, const std::string& what) {
            if (s < 0 || static_cast<Size>(s) >= live_.size() || live_[static_cast<Size>(s)]) return;
            live_what_.push_back(what);
            live_[static_cast<Size>(s)] = live_what_.size();
        };
        for (const auto& c : consumers_) mark(c.slot, c.what);
        for (const auto& d : duties_) mark(d.first, "a PWM duty");
        for (const auto& k : sinks_) mark(k.slot, "a controlled source");
        for (Size k = 0; k < py_read_.size(); ++k) {
            if (py_read_[k]) mark(static_cast<Index>(k), "a Python switch function that reads it (get('" + slot_names_[k] + "'))");
        }
        // a block with no declared output acts by a side effect (it writes b_extra, it
        // calls Python): what it reads is used
        for (const auto& b : blocks_) {
            if (!b.writes.empty()) continue;
            for (const Read& r : b.reads) mark(r.slot, "block '" + b.name + "'");
        }
        direct_.assign(live_.size(), 0);   // read by a consumer itself, not only upstream of one
        for (Size k = 0; k < live_.size(); ++k) direct_[k] = live_[k] != 0;
        for (bool changed = true; changed;) {
            changed = false;
            for (const auto& b : blocks_) {
                Size w = 0;
                for (const Index s : b.writes)
                    if (s >= 0 && live_[static_cast<Size>(s)]) w = live_[static_cast<Size>(s)];
                if (!w) continue;
                for (const Read& r : b.reads) {
                    if (r.slot < 0 || live_[static_cast<Size>(r.slot)]) continue;
                    live_[static_cast<Size>(r.slot)] = w;
                    changed = true;
                }
            }
        }
        // a PWM block's duty / frequency is a PWM duty like a registered one (an inf duty
        // held the switch ON without a word; Python's pwm_on(inf) refuses)
        for (const auto& b : blocks_) {
            if (b.kind != "PwmGenerator") continue;
            bool lv = false;
            for (const Index s : b.writes) lv = lv || (s >= 0 && live_[static_cast<Size>(s)] != 0);
            if (!lv) continue;
            for (const Read& r : b.reads)
                if (r.slot >= 0) direct_[static_cast<Size>(r.slot)] = 1;
        }
    }

    /// Memory is a consumer: a block on the way to a circuit consumer whose STORED state
    /// holds a non-finite value is refused, naming the block that produced the value it
    /// read (one tick of +inf into an integrator left its state at inf for the whole run;
    /// the limiter after it then pinned the duty at its bound, silently). A block that
    /// clamps its own state and ends finite goes on. Run after the updates of every pass
    /// while `watch_` is set: from the first non-finite value written by a block or set on
    /// a channel (watch_on_ takes every block's count there, before anything can have
    /// stored it; a block's limits may be +-inf by design) until no signal or published
    /// value a consumer can reach holds one, so a value that arrives from an earlier pass,
    /// another rate group or a later block is seen too.
    /// shortcut: not seen: the producer's own state in the step it first writes the value
    /// (an integrator overflowing from finite inputs; its output is judged where it is
    /// used), and a block whose start sentinel (SampleHold's t0 = -inf) is replaced by the
    /// bad value in one step; a state restored non-finite from a snapshot. Give such a
    /// state its own check if one bites.
    void stored_check_() {
        live_slots_();
        for (Size i = 0; i < blocks_.size(); ++i) {
            const auto& b = blocks_[i];
            if (!b.nonfin || i >= stored_base_.size() || !(b.nonfin() > stored_base_[i])) continue;
            Size w = 0;
            for (const Index s : b.writes)
                if (s >= 0 && live_[static_cast<Size>(s)]) w = live_[static_cast<Size>(s)];
            if (!w) continue;   // a monitoring block: nothing reads what it stores
            std::string ch, src = b.name;
            Real v = std::numeric_limits<Real>::quiet_NaN();
            for (const Read& r : b.reads) {
                if (r.slot < 0) continue;
                const Size k = static_cast<Size>(r.slot);
                const Real in = k < pub_.size() && !std::isfinite(pub_[k]) ? pub_[k] : ctx_.sig[k];
                if (std::isfinite(in)) continue;
                ch = slot_names_[k];
                v = in;
                src.clear();   // a channel set from outside has no producer block
                for (const auto& o : blocks_)
                    for (const Index ws : o.writes) if (ws == r.slot) src = o.name;
                if (inf_from_[k]) src = blocks_[inf_from_[k] - 1].name;
                break;
            }
            throw events::NonFiniteControlError(
                ch, src, ctx_.t, v, ch.empty() ? "stored state" : "value",
                "the stored state of block '" + b.name + "' (a value kept in memory is used on "
                "every later tick), on the way to " + live_what_[w - 1]);
        }
        // only what a consumer can reach keeps the watch: a monitoring channel that stays
        // NaN (and a monitoring block's state) must not cost a check on every later pass
        bool any = false;
        for (Size k = 0; k < live_.size(); ++k) {
            if (live_[k] && (!std::isfinite(ctx_.sig[k]) || (k < pub_.size() && !std::isfinite(pub_[k])))) {
                any = true;
                break;
            }
        }
        watch_ = any;
    }

    void watch_on_() {
        if (watch_) return;
        watch_ = true;
        stored_base_.assign(blocks_.size(), 0);
        for (Size q = 0; q < blocks_.size(); ++q)
            if (blocks_[q].nonfin) stored_base_[q] = blocks_[q].nonfin();
    }

    /// Block i wrote the non-finite `v` on slot `s` (-1: it refused its own state).
    void nonfinite_(Size i, Index s, Real v, const std::string& detail) {
        live_slots_();
        watch_on_();   // stored_check_ after every pass until the value is gone
        const auto& blk = blocks_[i];
        Size w = s >= 0 ? live_[static_cast<Size>(s)] : Size{0};
        if (s < 0) {
            for (const Index o : blk.writes)
                if (o >= 0 && live_[static_cast<Size>(o)]) w = live_[static_cast<Size>(o)];
        }
        const std::string ch = s >= 0 ? slot_names_[static_cast<Size>(s)] : std::string{};
        // +-inf is a value a limiter, a saturation, a comparator or a min / max downstream
        // turns into a correct finite one (1/t at t = 0 into a clamp): judged where it
        // REACHES a consumer, naming the block that produced it. NaN is never a value and
        // some blocks swallow it (fmin / fmax, comparisons): refused where it is produced.
        Size src = i;
        if (w && s >= 0 && std::isinf(v)) {
            for (const Read& r : blk.reads) {
                if (r.slot < 0) continue;
                const Size k = static_cast<Size>(r.slot);
                if (inf_from_[k] && std::isinf(ctx_.sig[k])) { src = inf_from_[k] - 1; break; }
            }
            inf_from_[static_cast<Size>(s)] = src + 1;
            if (!direct_[static_cast<Size>(s)]) return;
        }
        if (w && s >= 0 && std::isnan(v)) {   // an inf that became NaN here: its first producer
            for (const Read& r : blk.reads) {
                if (r.slot < 0) continue;
                const Size k = static_cast<Size>(r.slot);
                if (inf_from_[k] && !std::isfinite(ctx_.sig[k])) { src = inf_from_[k] - 1; break; }
            }
        }
        if (w || (s < 0 && blk.writes.empty())) {
            throw events::NonFiniteControlError(ch, blocks_[src].name, ctx_.t, v, detail,
                                                w ? live_what_[w - 1] : std::string{});
        }
        if (!nonfinite_note_.empty()) return;
        nonfinite_note_ = std::format(
            "control: the {} of block '{}'{} is {} at t = {:.12g} s. No switch gate, PWM duty or "
            "controlled source built on the graph reads it and no Python switch function has read "
            "it (get) so far, so the run goes on; told once per run (later non-finite values on "
            "unused channels are not listed).",
            detail, blk.name, ch.empty() ? std::string{} : " on channel '" + ch + "'", v, ctx_.t);
        if (note_fn_) note_fn_(nonfinite_note_);
    }

    void sync_duties() noexcept {
        for (auto& [s, reg] : duties_) reg.value = sink_value(s);
    }

    void publish(const Group& g) {
        for (Index s : g.out_slots) {
            pub_[static_cast<Size>(s)] = ctx_.sig[static_cast<Size>(s)];
        }
    }

    /// One pass at instant `tx`: the due groups (and group 0 when
    /// `every_call`) in schedule order, outputs then updates.
    void run_pass(Real tx, const Vector* x, Real dt0, bool every_call,
                  Real record_t) {
        compile();
        for (Size gi = 1; gi < groups_.size(); ++gi) {
            auto& g = groups_[gi];
            if (g.continuous) continue;
            if (g.pending && tx >= g.pending_at - tick_tol(g)) {
                publish(g);
                g.pending = false;
            }
        }
        due_.assign(groups_.size(), 0);
        due_[0] = every_call ? 1 : 0;
        bool any = every_call;
        auto& tau = tau_;   // a member scratch: no allocation per call
        tau.assign(groups_.size(), Real{0});
        for (Size gi = 1; gi < groups_.size(); ++gi) {
            auto& g = groups_[gi];
            if (g.continuous) continue;
            tau[gi] = t0_ + g.offset + static_cast<Real>(g.k) * g.period;
            // Label time on the fixed grid: the old scheduler's rule,
            // t >= due - 1e-9*dt and due < t_end - 1e-9*dt.
            const Real tol = fixed_label_pass_ ? Real{1e-9} * solver_dt_
                                               : tick_tol(g);
            bool hit = false;
            if (fixed_queue_pass_) {
                hit = gi < queued_.size() && queued_[gi] != 0;
                // due on the graph's grid but not taken: the queue's last
                // instant is < t_end, so this is a run's last call
                if (!hit && tx >= tau[gi] - tol) stash_ = true;
            } else {
                if (fixed_label_pass_ && !(tau[gi] < pass_t_end_ - tol)) {
                    // left out by the horizon only: a resume at this
                    // label serves it with this call's state
                    if (tx >= tau[gi] - tol) stash_ = true;
                    continue;
                }
                hit = tx >= tau[gi] - tol;
            }
            if (hit) {
                due_[gi] = 1;
                any = true;
                g.jitter_max = std::max(g.jitter_max, tx - tau[gi]);
                ++g.k;
                ++g.n_ticks;
                if (g.delay == Delay::OneSample) publish(g);
            }
        }
        if (fixed_queue_pass_) std::fill(queued_.begin(), queued_.end(), 0);
        if (!any) {
            sync_duties();   // a pending publication may have landed
            return;
        }
        if (every_call) ++groups_[0].n_ticks;
        ctx_.t = has_rates() ? tx : record_t;
        ctx_.x = x;
        ctx_.b_extra = &b_extra_map_;
        std::uint64_t n = 0;
        for (Size i : order_) {
            const auto g = static_cast<Size>(blocks_[i].group);
            if (!due_[g]) continue;
            ctx_.dt = g == 0 ? dt0 : groups_[g].period;
            step_checked_(i);
            ++n;
        }
        if (has_update_) {
            for (Size i : order_) {
                const auto g = static_cast<Size>(blocks_[i].group);
                if (!due_[g] || !blocks_[i].update) continue;
                ctx_.dt = g == 0 ? dt0 : groups_[g].period;
                blocks_[i].update(ctx_);
            }
        }
        if (watch_) [[unlikely]] stored_check_();
        ++n_evals_;
        n_block_evals_ += n;
        for (Size gi = 1; gi < groups_.size(); ++gi) {
            if (groups_[gi].continuous || !due_[gi]) continue;
            auto& g = groups_[gi];
            if (g.delay == Delay::Zero) {
                publish(g);
            } else if (g.delay == Delay::Time) {
                g.pending = true;
                g.pending_at = tau[gi] + g.delay_time;
            }
        }
        sync_duties();
        if (!recordings_.empty()) {
            recording_times_.push_back(record_t);
            for (auto& rec : recordings_) {
                rec.history.push_back(ctx_.sig[static_cast<Size>(rec.slot)]);
            }
        }
    }

    std::string loop_message(const std::vector<std::vector<Size>>& succ) const {
        // Tarjan SCC; report the first component with > 1 block.
        const Size n = blocks_.size();
        std::vector<Index> idx(n, -1), low(n, 0);
        std::vector<bool> on(n, false);
        std::vector<Size> st;
        Index counter = 0;
        std::vector<std::vector<Size>> comps;
        std::function<void(Size)> visit = [&](Size v) {
            idx[v] = low[v] = counter++;
            st.push_back(v);
            on[v] = true;
            for (Size w : succ[v]) {
                if (idx[w] < 0) {
                    visit(w);
                    low[v] = std::min(low[v], low[w]);
                } else if (on[w]) {
                    low[v] = std::min(low[v], idx[w]);
                }
            }
            if (low[v] == idx[v]) {
                std::vector<Size> comp;
                Size w;
                do {
                    w = st.back();
                    st.pop_back();
                    on[w] = false;
                    comp.push_back(w);
                } while (w != v);
                if (comp.size() > 1) comps.push_back(std::move(comp));
            }
        };
        for (Size v = 0; v < n; ++v) if (idx[v] < 0) visit(v);
        std::string msg = "control graph: algebraic loop through blocks ";
        if (!comps.empty()) {
            auto comp = comps.front();
            std::sort(comp.begin(), comp.end());
            for (Size k = 0; k < comp.size(); ++k) {
                msg += (k ? ", '" : "'") + blocks_[comp[k]].name + "'";
            }
        }
        msg += " (each output depends on its input in the same instant). "
               "Insert a DelayBlock in the loop.";
        return msg;
    }

    void build_continuous_subgraph_() {
        ContinuousSubgraph sg;
        auto is_cont_block = [&](Size bi) {
            const int gi = blocks_[bi].group;
            return gi >= 0 && static_cast<Size>(gi) < groups_.size()
                && groups_[static_cast<Size>(gi)].continuous;
        };
        std::unordered_map<Index, Index> probe_map;
        std::unordered_map<Index, Index> cont_slot_map;
        for (Size bi : order_) {
            if (!is_cont_block(bi)) continue;
            for (Index sl : blocks_[bi].writes) {
                if (sl >= 0 && cont_slot_map.find(sl) == cont_slot_map.end()) {
                    cont_slot_map.emplace(sl, static_cast<Index>(sg.cont_slot_ids.size()));
                    sg.cont_slot_ids.push_back(sl);
                }
            }
        }
        if (std::none_of(order_.begin(), order_.end(), is_cont_block)) {
            cont_sg_ = std::move(sg);
            cont_state_.init(nullptr);
            return;
        }
        sg.active = true;
        for (Size bi : order_) {
            if (!is_cont_block(bi)) continue;
            const auto& blk = blocks_[bi];
            const auto& d = *blk.cont_desc;
            if (!d.is_piecewise_linear() && sg.all_pwa) {
                sg.all_pwa = false;
                sg.first_non_pwa_block = blk.name;
                sg.first_non_pwa_kind = blk.kind.empty() ? d.kind_name : blk.kind;
            }
            ContinuousSubgraph::CompiledNode nd;
            nd.desc = d;
            nd.name = blk.name;
            nd.orig_block_idx = bi;
            for (const auto& inp : d.inputs) {
                ContinuousSubgraph::CompiledNode::InMap im;
                switch (inp.kind) {
                case ContinuousInput::Kind::Const:
                    im.mode = 0; im.const_val = inp.const_value; break;
                case ContinuousInput::Kind::Node:
                    if (inp.node_idx < 0) {
                        im.mode = 5;
                    } else {
                        auto it = probe_map.find(inp.node_idx);
                        if (it == probe_map.end()) {
                            const Index p_idx = static_cast<Index>(sg.probes.size());
                            sg.probes.push_back({inp.node_idx});
                            it = probe_map.emplace(inp.node_idx, p_idx).first;
                        }
                        im.mode = 1; im.idx = it->second;
                    }
                    break;
                case ContinuousInput::Kind::Channel:
                    if (inp.slot < 0) {
                        im.mode = 5;
                    } else {
                        auto it = cont_slot_map.find(inp.slot);
                        if (it != cont_slot_map.end()) {
                            im.mode = 3; im.idx = it->second;
                        } else {
                            im.mode = 2; im.idx = inp.slot;
                        }
                    }
                    break;
                case ContinuousInput::Kind::Time:
                    im.mode = 4; sg.uses_time = true; break;
                case ContinuousInput::Kind::Dt:
                    im.mode = 0; im.const_val = Real{0}; break;
                }
                nd.in_maps.push_back(im);
            }
            for (Index osl : blk.writes) {
                auto it = cont_slot_map.find(osl);
                nd.out_cont_idx.push_back(it != cont_slot_map.end() ? it->second : Index{-1});
            }
            const Size node_pos = sg.nodes.size();
            if (d.kind == ContinuousBlockKind::PIController) {
                nd.xc_idx = static_cast<Index>(sg.states.size());
                sg.states.push_back({d.p4, Real{1}, blk.name + ".integrator_state"});
                if (std::isfinite(d.p2) || std::isfinite(d.p3)) {
                    nd.pwa_idx = static_cast<int>(sg.pwas.size());
                    sg.pwas.push_back({node_pos, d.kind, d.p2, d.p3, 0, blk.name});
                }
            } else if (d.kind == ContinuousBlockKind::PIDController) {
                nd.xc_idx = static_cast<Index>(sg.states.size());
                sg.states.push_back({d.p4, Real{1}, blk.name + ".integrator_state"});
                if (d.p5 != Real{0} && d.p6 > Real{0}) {
                    nd.xc2_idx = static_cast<Index>(sg.states.size());
                    sg.states.push_back({Real{0}, d.p6, blk.name + ".deriv_state"});
                }
            } else if (d.kind == ContinuousBlockKind::Integrator) {
                nd.xc_idx = static_cast<Index>(sg.states.size());
                sg.states.push_back({d.p4, Real{1}, blk.name + ".state"});
                if (std::isfinite(d.p1) || std::isfinite(d.p2)) {
                    nd.pwa_idx = static_cast<int>(sg.pwas.size());
                    sg.pwas.push_back({node_pos, d.kind, d.p1, d.p2, 0, blk.name});
                }
            } else if (d.kind == ContinuousBlockKind::FirstOrderLowPass && d.p0 > Real{0}) {
                nd.xc_idx = static_cast<Index>(sg.states.size());
                sg.states.push_back({d.p4, d.p0, blk.name + ".state"});
            } else if (d.kind == ContinuousBlockKind::Comparator) {
                nd.cmp_idx = static_cast<int>(sg.cmps.size());
                sg.cmps.push_back({node_pos, d.outputs.empty() ? Index{-1} : d.outputs[0],
                                   d.p0, d.p1, d.p2, d.p3, d.b0, blk.name});
            } else if (d.kind == ContinuousBlockKind::Limiter) {
                if (std::isfinite(d.p0) || std::isfinite(d.p1)) {
                    nd.pwa_idx = static_cast<int>(sg.pwas.size());
                    sg.pwas.push_back({node_pos, d.kind, d.p0, d.p1, 0, blk.name});
                }
            } else if (d.kind == ContinuousBlockKind::OpAmp) {
                if (std::isfinite(d.p1) || std::isfinite(d.p2)) {
                    nd.pwa_idx = static_cast<int>(sg.pwas.size());
                    sg.pwas.push_back({node_pos, d.kind, d.p1, d.p2, 0, blk.name});
                }
            } else if (d.kind == ContinuousBlockKind::LookupTable1D && d.vec0.size() >= 2) {
                nd.pwa_idx = static_cast<int>(sg.pwas.size());
                sg.pwas.push_back({node_pos, d.kind,
                                   -std::numeric_limits<Real>::infinity(),
                                   std::numeric_limits<Real>::infinity(),
                                   static_cast<int>(d.vec0.size()), blk.name});
            }
            sg.nodes.push_back(std::move(nd));
        }
        std::unordered_map<Index, Index> out_slot_map;
        for (const auto& s : sinks_) {
            if (cont_slot_map.find(s.slot) == cont_slot_map.end()) continue;
            auto it = out_slot_map.find(s.slot);
            if (it == out_slot_map.end()) {
                const Index oi = static_cast<Index>(sg.sink_out_slots.size());
                sg.sink_out_slots.push_back(s.slot);
                it = out_slot_map.emplace(s.slot, oi).first;
            }
            sg.sinks.push_back({it->second, s.row, s.gain, s.slot});
        }
        for (const auto& s : sg.sinks) {
            if (s.mna_row < 0) continue;
            for (const auto& pr : sg.probes) {
                if (pr.mna_idx >= 0) sg.jac_pattern.push_back({s.mna_row, pr.mna_idx});
            }
        }
        cont_sg_ = std::move(sg);
        cont_state_.init(cont_sg_.active ? &cont_sg_ : nullptr);
    }

    struct Recording { Index slot; std::vector<Real> history; };

    std::vector<Block> blocks_;
    Block pending_;
    std::vector<Size> order_;
    std::vector<BlockAdFn> ad_fns_;   // per block, may be empty (tick_jacobian)
    std::vector<std::string> reorders_;
    bool compiled_ = false;
    bool has_update_ = false;
    std::unordered_map<std::string, Index> slot_of_;
    std::vector<std::string> slot_names_;
    std::function<Index(const std::string&)> node_id_of_;
    ChainContext ctx_;
    std::unordered_map<Index, Real> b_extra_map_;
    std::vector<Recording> recordings_;
    std::vector<Real> recording_times_;
    std::uint64_t n_evals_ = 0;
    std::uint64_t n_block_evals_ = 0;
    struct Sink { Index slot; Index row; Real gain; };
    std::vector<Group> groups_{Group{}};     // group 0: every observer call
    std::vector<char> due_;
    std::vector<char> delayed_;
    std::vector<Real> pub_;
    std::deque<std::pair<Index, events::DutyRegister>> duties_;   // PWM legs
    std::vector<Sink> sinks_;
    struct Consumer { Index slot; std::string what; };
    std::vector<Consumer> consumers_;        // gates built on the chain's signals
    std::vector<Size> live_;                 // live_slots_
    std::vector<std::string> live_what_;
    std::vector<char> direct_;               // live_slots_: a consumer reads the slot itself
    std::vector<Size> inf_from_;             // 1 + the block that produced the +-inf a slot holds
    std::array<Size, 6> live_sig_{};
    std::vector<Size> stored_base_;          // watch_on_: each block's non-finite count when the watch began
    bool watch_ = false;                     // a non-finite value was written or set and may still be held
    std::vector<char> py_read_;              // note_read: slots a Python switch function read
    Size n_py_read_ = 0;
    std::function<void(const std::string&)> note_fn_;
    std::string nonfinite_note_;             // the run's first unused non-finite value
    std::uint64_t n_calls_ = 0;
    // require_continuous_bound: the run that last synced the continuous
    // part, the run that last called the chain, and its first instant
    std::uint64_t sync_epoch_ = ~std::uint64_t{0};
    std::uint64_t seen_epoch_ = ~std::uint64_t{0};
    Real seen_t_ = Real{0};
    Real last_t_ = Real{0};
    bool dt_given_ = false;
    bool group0_used_ = true;
    Real t0_ = Real{0};
    Real solver_dt_ = Real{0};
    Real solver_dt_err_ = Real{0};   // round-off of an inferred solver_dt_ (t - last_t_)
    bool after_ticks_ = false;   // the last call was a variable-step tick
    bool label_time_ = false;
    bool fixed_label_pass_ = false;
    bool queue_driven_ = false;
    bool fixed_queue_pass_ = false;
    std::vector<char> queued_;
    std::vector<Real> tau_;
    Vector horizon_x_;
    Real horizon_t_ = Real{0};
    bool has_horizon_x_ = false;
    bool restored_ = false;   // a restore_state since the last call
    bool stash_ = false;
    Real t_end_ = std::numeric_limits<Real>::infinity();
    Real pass_t_end_ = std::numeric_limits<Real>::infinity();   // this call's horizon
    ContinuousSubgraph cont_sg_;
    ContinuousRuntimeState cont_state_;
};


/// A graph's driven-source b_extra with its declared jump instants
/// (`next_jump_after`), both called in C++.
struct ChainBExtra {
    BlockChain* chain = nullptr;
    std::function<Vector(Real)> fn;
};


/// A graph's tick callback handed to the variable-step engine.
struct ChainTick {
    BlockChain* chain = nullptr;
    std::function<void(Real, const Vector&)> fn;
    /// make_queue_tick: the rate group it marks (0: not a queue tick).
    int group = 0;
};

/// design D11 3.: a kernel entry point marks the graphs whose rate groups
/// it was given queue-driven for that run only (reset on return and on a
/// throw); outside such a run a graph ticks itself.
class QueueDrivenGuard {
public:
    QueueDrivenGuard() = default;
    QueueDrivenGuard(const QueueDrivenGuard&) = delete;
    QueueDrivenGuard& operator=(const QueueDrivenGuard&) = delete;
    ~QueueDrivenGuard() {
        for (auto* c : on_) c->set_queue_driven(false);
    }
    void drive(BlockChain& c) {
        for (auto* o : on_) if (o == &c) return;
        c.set_queue_driven(true);
        on_.push_back(&c);
    }
private:
    std::vector<BlockChain*> on_;
};


// =============================================================================
// make_chain_switch_fn — a switch_fn(t) from chain signals
// =============================================================================

/// Switch `idx` is ON when its signal is > 0.5. Signals are resolved to
/// slots now (a name no block writes reads 0).
[[nodiscard]] inline std::function<topology::SwitchStateMask(Real)>
make_chain_switch_fn(BlockChain& chain, Size num_switches,
                     const std::vector<std::pair<std::string, Index>>&
                         channel_to_switch) {
    std::vector<std::pair<Index, Index>> pairs;
    for (const auto& [ch, idx] : channel_to_switch) {
        pairs.emplace_back(chain.slot(ch), idx);
        chain.note_consumer(pairs.back().first, "the gate of switch index " + std::to_string(idx));
    }
    auto* chain_ptr = &chain;
    return [chain_ptr, num_switches, pairs](Real t) {
        topology::SwitchStateMask mask{num_switches};
        for (const auto& [s, idx] : pairs) {
            const Real v = chain_ptr->sink_value(s);
            if (v > Real{0.5}) {
                mask.set(static_cast<Size>(idx), true);
            } else if (!(v <= Real{0.5})) [[unlikely]] {   // NaN read as OFF before
                chain_ptr->refuse_gate(s, idx, t, v);
            }
        }
        return mask;
    };
}


/// A PWM gate whose duty is a graph signal (what its sinks see): one
/// events::CarrierPwm per leg, reading a DutyRegister the chain keeps
/// equal to the signal (BlockChain::duty_register). Bit `idx` is ON while
/// the carrier position u < duty - tol, the comparison of
/// pulsim.control.pwm_on operation for operation. Runs in C++, no GIL.
/// The chain must outlive the gate.
struct ChainPwmGate {
    Size num_switches = 0;
    std::vector<events::CarrierPwm> legs;   // one switch each, distinct bits
    std::vector<Index> leg_slots;           // the duty slot of each leg
    BlockChain* chain = nullptr;            // require_continuous_bound

    /// Leg on switch `idx` whose duty is what slot `slot`'s sinks see.
    void add_leg(BlockChain& chain, Index slot, Index idx, Real period, Real phase) {
        for (const auto& l : legs) {
            if (l.hs == idx) {
                throw std::invalid_argument(
                    "make_pwm_gate: switch bit " + std::to_string(idx)
                    + " is driven by two legs");
            }
        }
        this->chain = &chain;
        chain.note_consumer(slot, "the PWM duty of switch index " + std::to_string(idx));
        legs.push_back(events::CarrierPwm{period, phase, chain.duty_register(slot), idx});
        leg_slots.push_back(slot);
    }

    [[nodiscard]] topology::SwitchStateMask operator()(Real t) const {
        if (chain != nullptr) chain->require_continuous_bound(t);
        topology::SwitchStateMask mask{num_switches};
        for (const auto& l : legs) l.apply(t, mask);
        return mask;
    }

    /// First gate edge strictly after `t` under the duties held now: each
    /// leg's period start and its OFF threshold. A tick that moves a duty
    /// makes the answer stale: trbdf2 re-queries after a tick, pwl after
    /// every observer call (a loop ticks through its observer).
    [[nodiscard]] Real next_edge_after(Real t) const {
        Real best = std::numeric_limits<Real>::infinity();
        for (const auto& l : legs) best = std::min(best, l.next_edge(t));
        return best;
    }
};

/// A discrete gate (task 6.2): bit `idx` is ON while its signal (what the
/// sinks see) exceeds 0.5. The signal moves only when a rate group
/// publishes, so the gate's edges are among the graph's publication
/// instants (`next_jump_after`, which a label-time graph leaves
/// undeclared): engines land them instead of sampling the gate. The
/// chain must outlive the gate.
struct ChainSignalGate {
    BlockChain* chain = nullptr;
    Size num_switches = 0;
    std::vector<std::pair<Index, Index>> pairs;   // (slot, switch index)

    [[nodiscard]] topology::SwitchStateMask operator()(Real t) const {
        chain->require_continuous_bound(t);
        topology::SwitchStateMask mask{num_switches};
        for (const auto& [s, idx] : pairs) {
            const Real v = chain->sink_value(s);
            if (v > Real{0.5}) {
                mask.set(static_cast<Size>(idx), true);
            } else if (!(v <= Real{0.5})) [[unlikely]] {   // NaN read as OFF before
                chain->refuse_gate(s, idx, t, v);
            }
        }
        return mask;
    }

    [[nodiscard]] Real next_edge_after(Real t) const {
        return chain->next_jump_after(t);
    }
};

}  // namespace pulsim::blockchain
