// SPDX-License-Identifier: MIT
//
// Pulsim — control blocks ported from `pulsim.control` to the control
// graph (add-compiled-control-graph, task 5). Each one reproduces its
// Python class operation for operation (same expressions, same order),
// so the two are bit-identical; python/tests/test_control_graph_blocks.py
// checks it on 10^4 random inputs per block.
//
// Direct feedthrough: every input of these blocks is direct feedthrough
// except DelayBlock's (its output is the input of `samples` evaluations
// ago, so it breaks an algebraic loop). DelayBlock is two-phase: `step`
// writes the held output, `update` (after every block has run) shifts
// in this evaluation's input.

#pragma once

#include "pulsim/blockchain/block_adapters.hpp"
#include "pulsim/blockchain/block_laws.h"
#include "pulsim/blockchain/chain.hpp"

#include <algorithm>
#include <cmath>
#include <deque>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace pulsim::blockchain {

/// y[k] = x[k - samples]; the first `samples` outputs are
/// `initial_value`. Mirrors `pulsim.control.DelayBlock`.
struct DelayBlock {
    Size samples = 1;
    Real initial_value = Real{0};
    std::deque<Real> buf;
    template <class F> void fields(F&& f) { f(samples); f(initial_value); f(buf); }

    void reset() { buf.assign(samples, initial_value); }

    [[nodiscard]] Real output() {
        if (buf.size() != samples) reset();
        return buf.front();
    }

    void push(Real x) {
        if (buf.size() != samples) reset();
        buf.pop_front();
        buf.push_back(x);
    }
};

inline StepResetPair make_delay_step(BlockChain& chain,
                                     std::shared_ptr<DelayBlock> blk,
                                     InputRef x, std::string out_channel) {
    if (blk->samples < 1) {
        throw ControlGraphBuildError(
            "DelayBlock: samples must be >= 1 (got " +
            std::to_string(blk->samples) + ")");
    }
    const InputRef xi = chain.in(std::move(x), /*feedthrough=*/false);
    const Index o = chain.out(out_channel);
    StepResetPair p;
    p.step = [blk, o](ChainContext& ctx) { ctx.put(o, blk->output()); };
    p.update = [blk, xi](ChainContext& ctx) { blk->push(resolve(xi, ctx)); };
    p.reset = [blk]() { blk->reset(); };
    chain.capture(blk);
    ContinuousBlockDesc cd;
    cd.kind = ContinuousBlockKind::UnsupportedDiscrete;
    cd.kind_name = "DelayBlock";
    chain.set_pending_continuous(std::move(cd));
    return p;
}


// =============================================================================
// Python-exact ports (task 5.1). Every expression keeps the Python
// operand order (no FMA: the build passes -ffp-contract=off); min/max
// keep Python's argument order (min(a, b) returns b only if b < a).
// =============================================================================

// py_exact::min / max / clamp are in blocks.hpp (shared with PI, Limiter).

/// `pulsim.control.Comparator` (Schmitt trigger).
struct PyComparator {
    Real threshold = 0, hysteresis = 0, output_high = 1, output_low = 0;
    bool state = false;
    void reset() { state = false; }
    Real update(Real input_value) {
        Real st = state ? Real{1} : Real{0};
        const Real y = pl_comparator(threshold, hysteresis, output_high,
                                     output_low, &st, input_value);
        state = st != Real{0};
        return y;
    }
};

/// `pulsim.control.RateLimiter`.
struct PyRateLimiter {
    Real slew_up = 0, slew_down = 0, state = 0;
    void reset() { state = 0; }
    Real update(Real target, Real dt) {
        return pl_rate_limiter(slew_up, slew_down, &state, target, dt);
    }
};

/// `pulsim.control.SampleHold`.
struct PySampleHold {
    Real sample_period = 0, state = 0;
    Real t0 = -std::numeric_limits<Real>::infinity(), k = 0, n = 0;
    void reset() { state = 0; t0 = -std::numeric_limits<Real>::infinity(); k = 0; n = 0; }
    Real update(Real input_value, Real t) {
        return pl_sample_hold(sample_period, &state, &t0, &k, &n, input_value, t);
    }
    // A 3.1.0 snapshot held (period, value, last sample time): the next sample is one period
    // after that one, so t_0 = last_t and k = 1 (k = 0 before any sample); n = 0 (3.1.0
    // counted no calls: a t accumulated since then is read with the plain 64 ulp).
    void state_load(state_io::Reader& r) {
        if (!r.legacy) {
            r.raw(this, sizeof *this);
            return;
        }
        Real last_t = 0;
        r.raw(&sample_period, sizeof sample_period);
        r.raw(&state, sizeof state);
        r.raw(&last_t, sizeof last_t);
        t0 = last_t;
        k = std::isfinite(last_t) ? Real{1} : Real{0};
        n = 0;
    }
};

/// `pulsim.control.TransferFunction` (history lists, newest first).
struct PyTransferFunction {
    std::vector<Real> num, den;
    std::vector<Real> xh, yh;   // newest first; capacity num / max(1, den)
    int nx = 0, ny = 0;
    template <class F> void fields(F&& f) { f(num); f(den); f(xh); f(yh); f(nx); f(ny); }
    void reset() { nx = 0; ny = 0; }
    Real update(Real x) {
        xh.resize(num.size());
        yh.resize(std::max<Size>(1, den.size()));
        return pl_transfer_function(num.data(), static_cast<int>(num.size()),
                                    den.data(), static_cast<int>(den.size()),
                                    xh.data(), &nx, yh.data(), &ny, x);
    }
};

/// `pulsim.control.StateMachine`; mode 0 toggle, 1 level, 2 sr_latch.
struct PyStateMachine {
    int mode = 1;
    Real threshold = 0.5, high_value = 1, low_value = 0, state = 0;
    Real trigger_prev = 0;
    void reset() { state = 0; trigger_prev = 0; }
    Real update(Real trigger, Real set_, Real reset_) {
        return pl_state_machine(mode, threshold, high_value, low_value, &state,
                                &trigger_prev, trigger, set_, reset_);
    }
};

/// `pulsim.control.OpAmp`.
struct PyOpAmp {
    Real gain = 1e5, rail_min = 0, rail_max = 0;
    Real update(Real in_pos, Real in_neg) const {
        return pl_op_amp(gain, rail_min, rail_max, in_pos, in_neg);
    }
};

/// `pulsim.control.LookupTable1D`.
struct PyLookupTable1D {
    std::vector<Real> xs, ys;
    template <class F> void fields(F&& f) { f(xs); f(ys); }
    Real update(Real x) const {
        return pl_lookup_1d(xs.data(), ys.data(), static_cast<int>(xs.size()), x);
    }
};

/// `pulsim.control.MathBlock`; op 0 add 1 sub 2 mul 3 div 4 abs 5 neg
/// 6 sqrt 7 pow2.
struct PyMathBlock {
    int op = 0;
    Real update(Real a, Real b) const { return pl_math(op, a, b); }
};

/// `pulsim.control.MovingAverageFilter` (an EMA, despite the name).
struct PyEma {
    Real alpha = 0.9, state = 0;
    void reset() { state = 0; }
    Real update(Real x) { return pl_ema(alpha, &state, x); }
};

/// `pulsim.control.Differentiator`.
struct PyDifferentiator {
    Real alpha = 0.2, state = 0, prev_x = 0;
    void reset() { state = 0; prev_x = 0; }
    Real update(Real x, Real dt) {
        return pl_differentiator(alpha, &state, &prev_x, x, dt);
    }
};

/// `pulsim.control.Integrator` (backward Euler, clamped to its limits: it
/// reaches a limit and holds there while the input pushes further out).
struct PyIntegrator {
    Real gain = 1, state = 0;
    Real output_min = -std::numeric_limits<Real>::infinity();
    Real output_max = std::numeric_limits<Real>::infinity();
    void reset() { state = 0; }
    Real update(Real x, Real dt) {
        return pl_integrator(gain, output_min, output_max, &state, x, dt);
    }
};

/// `pulsim.control.PIDController` (trapezoidal I, filtered D on error).
struct PyPID {
    Real Kp = 1, Ki = 0, Kd = 0, alpha = 0.1;
    Real output_min = -std::numeric_limits<Real>::infinity();
    Real output_max = std::numeric_limits<Real>::infinity();
    Real integ = 0, deriv = 0, prev_error = 0;
    void reset() { integ = 0; deriv = 0; prev_error = 0; }
    Real update(Real setpoint, Real measured, Real dt) {
        return pl_pid(Kp, Ki, Kd, alpha, output_min, output_max, &integ,
                      &deriv, &prev_error, setpoint, measured, dt);
    }
};

/// `pulsim.control.FirstOrderLowPass` (with its initial state).
struct PyLowPass {
    Real tau = 0, state = 0;
    void reset() { state = 0; }
    Real update(Real input_value, Real dt) {
        return pl_low_pass(tau, &state, input_value, dt);
    }
};

/// `pulsim.control.PwmGenerator` + `pwm_on` (phase in seconds; the
/// carrier starts at t = +phase).
struct PyPwm {
    Real frequency = 0, phase = 0;
    void reset() {}
    Real update(Real duty, Real t) const {
        return pl_pwm(frequency, phase, duty, t);
    }
};

/// `pulsim.control.PLL` (angle in [0, 2*pi), Python's initial state).
struct PyPll {
    Real f_nominal = 60, Kp = 100, Ki = 1000;
    Real theta = 0, omega = 0, integ = 0;
    void reset() { theta = 0; omega = 2.0 * 3.141592653589793 * f_nominal; integ = 0; }
};

/// Block parameters by name (lists of reals; a scalar is a 1-list).
using PortedParams = std::map<std::string, std::vector<Real>>;

namespace detail {
inline Real param(const PortedParams& p, const std::string& kind,
                  const std::string& name) {
    auto it = p.find(name);
    if (it == p.end() || it->second.size() != 1) {
        throw ControlGraphBuildError(kind + ": parameter '" + name +
                                     "' missing or not a scalar");
    }
    return it->second.front();
}
inline std::vector<Real> list(const PortedParams& p, const std::string& name) {
    auto it = p.find(name);
    return it == p.end() ? std::vector<Real>{} : it->second;
}
inline void arity(const std::string& kind, Size got, Size want_in,
                  Size outs, Size want_out) {
    if (got != want_in || outs != want_out) {
        throw ControlGraphBuildError(
            kind + ": expects " + std::to_string(want_in) + " input(s) and " +
            std::to_string(want_out) + " output(s), got " +
            std::to_string(got) + " and " + std::to_string(outs));
    }
}
}  // namespace detail

/// Build a ported block of `kind` reading `inputs` (in the order the
/// kind documents) and writing `outputs`. Unknown kind: build error.
inline StepResetPair make_ported_step(BlockChain& chain, const std::string& kind,
                                      const PortedParams& p,
                                      std::vector<InputRef> inputs,
                                      const std::vector<std::string>& outputs) {
    using detail::param;
    const Size ni = inputs.size(), no = outputs.size();
    std::vector<InputRef> in;
    in.reserve(ni);
    for (auto& r : inputs) in.push_back(chain.in(std::move(r)));
    std::vector<Index> out;
    out.reserve(no);
    for (const auto& o : outputs) out.push_back(chain.out(o));
    StepResetPair r;
    auto unary = [&](auto blk) {   // one input, one output, stateful
        detail::arity(kind, ni, 1, no, 1);
        r.step = [blk, x = in[0], o = out[0]](ChainContext& c) {
            c.put(o, blk->update(resolve(x, c)));
        };
    };
    auto binary = [&](auto blk) {
        detail::arity(kind, ni, 2, no, 1);
        r.step = [blk, a = in[0], b = in[1], o = out[0]](ChainContext& c) {
            const Real va = resolve(a, c);
            c.put(o, blk->update(va, resolve(b, c)));
        };
    };
    if (kind == "comparator") {
        auto b = std::make_shared<PyComparator>();
        b->threshold = param(p, kind, "threshold");
        b->hysteresis = param(p, kind, "hysteresis");
        b->output_high = param(p, kind, "output_high");
        b->output_low = param(p, kind, "output_low");
        b->state = param(p, kind, "state") != Real{0};
        unary(b); r.reset = [b] { b->reset(); }; chain.capture(b);
        ContinuousBlockDesc cd;
        cd.kind = ContinuousBlockKind::Comparator;
        cd.kind_name = "Comparator";
        cd.inputs = {BlockChain::to_cinput(in[0])};
        cd.outputs = out;
        cd.p0 = b->threshold;
        cd.p1 = b->hysteresis;
        cd.p2 = b->output_high;
        cd.p3 = b->output_low;
        cd.b0 = b->state;
        chain.set_pending_continuous(std::move(cd));
        r.ad = [b, x = in[0], o = out[0]](AdTick& c) {
            AdReal st = c.state("state", b->state ? Real{1} : Real{0});
            const AdReal th = c.param("threshold", b->threshold);
            const AdReal hy = c.param("hysteresis", b->hysteresis);
            const AdReal hi = c.param("output_high", b->output_high);
            const AdReal lo = c.param("output_low", b->output_low);
            const AdReal y = pl_comparator(th, hy, hi, lo, &st, c.in(x, "input"));
            c.state_after("state", st);
            c.put(o, y);
        };
    } else if (kind == "rate_limiter") {
        auto b = std::make_shared<PyRateLimiter>();
        b->slew_up = param(p, kind, "slew_up");
        b->slew_down = param(p, kind, "slew_down");
        b->state = param(p, kind, "state");
        binary(b); r.reset = [b] { b->reset(); }; chain.capture(b);
        ContinuousBlockDesc cd;
        cd.kind = ContinuousBlockKind::UnsupportedDiscrete;
        cd.kind_name = "RateLimiter";
        chain.set_pending_continuous(std::move(cd));
        r.ad = [b, x = in[0], d = in[1], o = out[0]](AdTick& c) {
            AdReal st = c.state("state", b->state);
            const AdReal up = c.param("slew_up", b->slew_up);
            const AdReal dn = c.param("slew_down", b->slew_down);
            const AdReal tg = c.in(x, "target");
            const AdReal y = pl_rate_limiter(up, dn, &st, tg, c.in(d, "dt"));
            c.state_after("state", st);
            c.put(o, y);
        };
    } else if (kind == "sample_hold") {
        auto b = std::make_shared<PySampleHold>();
        b->sample_period = param(p, kind, "sample_period");
        b->state = param(p, kind, "state");
        b->t0 = param(p, kind, "t0");
        b->k = param(p, kind, "k");
        b->n = param(p, kind, "n");
        binary(b); r.reset = [b] { b->reset(); }; chain.capture(b);
        ContinuousBlockDesc cd;
        cd.kind = ContinuousBlockKind::UnsupportedDiscrete;
        cd.kind_name = "SampleHold";
        chain.set_pending_continuous(std::move(cd));
        r.ad = [b, x = in[0], tt = in[1], o = out[0]](AdTick& c) {
            AdReal st = c.state("state", b->state);
            AdReal a0 = c.state("t0", b->t0);
            AdReal kk = c.state("k", b->k);
            AdReal nn = c.state("n", b->n);
            const AdReal per = c.param("sample_period", b->sample_period);
            const AdReal v = c.in(x, "input");
            const AdReal y = pl_sample_hold(per, &st, &a0, &kk, &nn, v, c.in(tt, "t"));
            c.state_after("state", st);
            c.state_after("t0", a0);
            c.state_after("k", kk);
            c.state_after("n", nn);
            c.put(o, y);
        };
    } else if (kind == "transfer_function") {
        auto b = std::make_shared<PyTransferFunction>();
        b->num = detail::list(p, "num");
        b->den = detail::list(p, "den");
        b->xh = detail::list(p, "x_hist");
        b->yh = detail::list(p, "y_hist");
        b->nx = static_cast<int>(b->xh.size());
        b->ny = static_cast<int>(b->yh.size());
        // capacity before the first update (update() resizes to it)
        b->xh.resize(std::max(b->xh.size(), b->num.size()));
        b->yh.resize(std::max<Size>(b->yh.size(), std::max<Size>(1, b->den.size())));
        unary(b); r.reset = [b] { b->reset(); }; chain.capture(b);
        ContinuousBlockDesc cd;
        cd.kind = ContinuousBlockKind::UnsupportedDiscrete;
        cd.kind_name = "TransferFunction";
        chain.set_pending_continuous(std::move(cd));
        r.ad = [b, x = in[0], o = out[0]](AdTick& c) {
            const Size nn = b->num.size(), nd = b->den.size();
            std::vector<AdReal> num(nn), den(nd);
            std::vector<AdReal> xh(nn), yh(std::max<Size>(1, nd));
            for (Size i = 0; i < nn; ++i) num[i] = c.param("num[" + std::to_string(i) + "]", b->num[i]);
            for (Size i = 0; i < nd; ++i) den[i] = c.param("den[" + std::to_string(i) + "]", b->den[i]);
            for (Size i = 0; i < xh.size(); ++i)
                xh[i] = c.state("x_hist[" + std::to_string(i) + "]", i < b->xh.size() ? b->xh[i] : Real{0});
            for (Size i = 0; i < yh.size(); ++i)
                yh[i] = c.state("y_hist[" + std::to_string(i) + "]", i < b->yh.size() ? b->yh[i] : Real{0});
            int nx = b->nx, ny = b->ny;
            const AdReal y = pl_transfer_function(num.data(), static_cast<int>(nn), den.data(),
                                                  static_cast<int>(nd), xh.data(), &nx, yh.data(),
                                                  &ny, c.in(x, "x"));
            for (Size i = 0; i < xh.size(); ++i) c.state_after("x_hist[" + std::to_string(i) + "]", xh[i]);
            for (Size i = 0; i < yh.size(); ++i) c.state_after("y_hist[" + std::to_string(i) + "]", yh[i]);
            c.put(o, y);
        };
    } else if (kind == "state_machine") {
        auto b = std::make_shared<PyStateMachine>();
        b->mode = static_cast<int>(param(p, kind, "mode"));
        b->threshold = param(p, kind, "threshold");
        b->high_value = param(p, kind, "high_value");
        b->low_value = param(p, kind, "low_value");
        b->state = param(p, kind, "state");
        b->trigger_prev = param(p, kind, "trigger_prev");
        detail::arity(kind, ni, 3, no, 1);
        r.step = [b, t = in[0], s = in[1], q = in[2], o = out[0]](ChainContext& c) {
            const Real vt = resolve(t, c), vs = resolve(s, c);
            c.put(o, b->update(vt, vs, resolve(q, c)));
        };
        r.reset = [b] { b->reset(); }; chain.capture(b);
        ContinuousBlockDesc cd;
        cd.kind = ContinuousBlockKind::UnsupportedDiscrete;
        cd.kind_name = "StateMachine";
        chain.set_pending_continuous(std::move(cd));
        r.ad = [b, t = in[0], s = in[1], q = in[2], o = out[0]](AdTick& c) {
            AdReal st = c.state("state", b->state);
            AdReal tp = c.state("trigger_prev", b->trigger_prev);
            const AdReal th = c.param("threshold", b->threshold);
            const AdReal hi = c.param("high_value", b->high_value);
            const AdReal lo = c.param("low_value", b->low_value);
            const AdReal vt = c.in(t, "trigger");
            const AdReal vs = c.in(s, "set");
            const AdReal y = pl_state_machine(b->mode, th, hi, lo, &st, &tp, vt, vs, c.in(q, "reset"));
            c.state_after("state", st);
            c.state_after("trigger_prev", tp);
            c.put(o, y);
        };
    } else if (kind == "op_amp") {
        auto b = std::make_shared<PyOpAmp>();
        b->gain = param(p, kind, "gain");
        b->rail_min = param(p, kind, "rail_min");
        b->rail_max = param(p, kind, "rail_max");
        binary(b); r.reset = {};   // stateless
        ContinuousBlockDesc cd;
        cd.kind = ContinuousBlockKind::OpAmp;
        cd.kind_name = "OpAmp";
        cd.inputs = {BlockChain::to_cinput(in[0]), BlockChain::to_cinput(in[1])};
        cd.outputs = out;
        cd.p0 = b->gain;
        cd.p1 = b->rail_min;
        cd.p2 = b->rail_max;
        chain.set_pending_continuous(std::move(cd));
        r.ad = [b, x = in[0], y = in[1], o = out[0]](AdTick& c) {
            const AdReal g = c.param("gain", b->gain);
            const AdReal lo = c.param("rail_min", b->rail_min);
            const AdReal hi = c.param("rail_max", b->rail_max);
            const AdReal vp = c.in(x, "in_pos");
            c.put(o, pl_op_amp(g, lo, hi, vp, c.in(y, "in_neg")));
        };
    } else if (kind == "lookup_table_1d") {
        auto b = std::make_shared<PyLookupTable1D>();
        b->xs = detail::list(p, "xs");
        b->ys = detail::list(p, "ys");
        if (b->xs.size() != b->ys.size()) {
            throw ControlGraphBuildError("lookup_table_1d: xs and ys differ in length");
        }
        unary(b); r.reset = {};   // stateless
        ContinuousBlockDesc cd;
        cd.kind = ContinuousBlockKind::LookupTable1D;
        cd.kind_name = "LookupTable1D";
        cd.inputs = {BlockChain::to_cinput(in[0])};
        cd.outputs = out;
        cd.vec0 = b->xs;
        cd.vec1 = b->ys;
        chain.set_pending_continuous(std::move(cd));
        r.ad = [b, x = in[0], o = out[0]](AdTick& c) {
            const Size n = b->xs.size();
            std::vector<AdReal> xs(n), ys(n);
            for (Size i = 0; i < n; ++i) xs[i] = c.param("xs[" + std::to_string(i) + "]", b->xs[i]);
            for (Size i = 0; i < n; ++i) ys[i] = c.param("ys[" + std::to_string(i) + "]", b->ys[i]);
            c.put(o, pl_lookup_1d(xs.data(), ys.data(), static_cast<int>(n), c.in(x, "x")));
        };
    } else if (kind == "math") {
        auto b = std::make_shared<PyMathBlock>();
        b->op = static_cast<int>(param(p, kind, "op"));
        binary(b); r.reset = {};   // stateless
        ContinuousBlockDesc cd;
        cd.kind = ContinuousBlockKind::Math;
        cd.kind_name = "MathBlock";
        cd.inputs = {BlockChain::to_cinput(in[0]), BlockChain::to_cinput(in[1])};
        cd.outputs = out;
        cd.p0 = static_cast<Real>(b->op);
        chain.set_pending_continuous(std::move(cd));
        r.ad = [b, x = in[0], y = in[1], o = out[0]](AdTick& c) {
            const AdReal va = c.in(x, "a");
            c.put(o, pl_math(b->op, va, c.in(y, "b")));
        };
    } else if (kind == "first_order_low_pass") {
        auto b = std::make_shared<PyLowPass>();
        b->tau = param(p, kind, "tau");
        b->state = param(p, kind, "state");
        binary(b); r.reset = [b] { b->reset(); }; chain.capture(b);
        ContinuousBlockDesc cd;
        cd.kind = ContinuousBlockKind::FirstOrderLowPass;
        cd.kind_name = "FirstOrderLowPass";
        cd.inputs = {BlockChain::to_cinput(in[0])};
        cd.outputs = out;
        cd.p0 = b->tau;
        cd.p4 = b->state;
        chain.set_pending_continuous(std::move(cd));
        r.ad = [b, x = in[0], d = in[1], o = out[0]](AdTick& c) {
            AdReal st = c.state("state", b->state);
            const AdReal tau = c.param("tau", b->tau);
            const AdReal v = c.in(x, "input_value");
            const AdReal y = pl_low_pass(tau, &st, v, c.in(d, "dt"));
            c.state_after("state", st);
            c.put(o, y);
        };
    } else if (kind == "pwm") {
        auto b = std::make_shared<PyPwm>();
        b->frequency = param(p, kind, "frequency");
        b->phase = param(p, kind, "phase");
        binary(b); r.reset = {};   // stateless
        ContinuousBlockDesc cd;
        cd.kind = ContinuousBlockKind::UnsupportedDiscrete;
        cd.kind_name = "PwmGenerator";
        chain.set_pending_continuous(std::move(cd));
    } else if (kind == "ema") {
        auto b = std::make_shared<PyEma>();
        b->alpha = param(p, kind, "alpha");
        b->state = param(p, kind, "state");
        unary(b); r.reset = [b] { b->reset(); }; chain.capture(b);
        ContinuousBlockDesc cd;
        cd.kind = ContinuousBlockKind::UnsupportedDiscrete;
        cd.kind_name = "MovingAverageFilter";
        chain.set_pending_continuous(std::move(cd));
        r.ad = [b, x = in[0], o = out[0]](AdTick& c) {
            AdReal st = c.state("state", b->state);
            const AdReal a = c.param("alpha", b->alpha);
            const AdReal y = pl_ema(a, &st, c.in(x, "input_value"));
            c.state_after("state", st);
            c.put(o, y);
        };
    } else if (kind == "integrator") {
        auto b = std::make_shared<PyIntegrator>();
        b->gain = param(p, kind, "gain");
        b->output_min = param(p, kind, "output_min");
        b->output_max = param(p, kind, "output_max");
        if (b->output_min > b->output_max) {
            throw ControlGraphBuildError("control graph: an Integrator's output_min exceeds its output_max");
        }
        b->state = param(p, kind, "state");
        binary(b); r.reset = [b] { b->reset(); }; chain.capture(b);
        ContinuousBlockDesc cd;
        cd.kind = ContinuousBlockKind::Integrator;
        cd.kind_name = "Integrator";
        cd.inputs = {BlockChain::to_cinput(in[0])};
        cd.outputs = out;
        cd.p0 = b->gain;
        cd.p1 = b->output_min;
        cd.p2 = b->output_max;
        cd.p4 = b->state;
        chain.set_pending_continuous(std::move(cd));
        r.ad = [b, x = in[0], d = in[1], o = out[0]](AdTick& c) {
            AdReal st = c.state("state", b->state);
            const AdReal g = c.param("gain", b->gain);
            const AdReal lo = c.param("output_min", b->output_min);
            const AdReal hi = c.param("output_max", b->output_max);
            const AdReal v = c.in(x, "x");
            const AdReal y = pl_integrator(g, lo, hi, &st, v, c.in(d, "dt"));
            c.state_after("state", st);
            c.put(o, y);
        };
    } else if (kind == "differentiator") {
        auto b = std::make_shared<PyDifferentiator>();
        b->alpha = param(p, kind, "alpha");
        b->state = param(p, kind, "state");
        b->prev_x = param(p, kind, "prev_x");
        binary(b); r.reset = [b] { b->reset(); }; chain.capture(b);
        ContinuousBlockDesc cd;
        cd.kind = ContinuousBlockKind::UnsupportedDiscrete;
        cd.kind_name = "Differentiator";
        chain.set_pending_continuous(std::move(cd));
        r.ad = [b, x = in[0], d = in[1], o = out[0]](AdTick& c) {
            AdReal st = c.state("state", b->state);
            AdReal px = c.state("prev_x", b->prev_x);
            const AdReal a = c.param("alpha", b->alpha);
            const AdReal v = c.in(x, "x");
            const AdReal y = pl_differentiator(a, &st, &px, v, c.in(d, "dt"));
            c.state_after("state", st);
            c.state_after("prev_x", px);
            c.put(o, y);
        };
    } else if (kind == "pid") {
        auto b = std::make_shared<PyPID>();
        b->Kp = param(p, kind, "Kp"); b->Ki = param(p, kind, "Ki");
        b->Kd = param(p, kind, "Kd"); b->alpha = param(p, kind, "alpha");
        b->output_min = param(p, kind, "output_min");
        b->output_max = param(p, kind, "output_max");
        b->integ = param(p, kind, "integrator_state");
        b->deriv = param(p, kind, "derivative_state");
        b->prev_error = param(p, kind, "prev_error");
        detail::arity(kind, ni, 3, no, 1);
        r.step = [b, s = in[0], m = in[1], d = in[2], o = out[0]](ChainContext& c) {
            const Real vs = resolve(s, c), vm = resolve(m, c);
            c.put(o, b->update(vs, vm, resolve(d, c)));
        };
        r.reset = [b] { b->reset(); }; chain.capture(b);
        ContinuousBlockDesc cd;
        cd.kind = ContinuousBlockKind::PIDController;
        cd.kind_name = "PIDController";
        cd.inputs = {BlockChain::to_cinput(in[0]), BlockChain::to_cinput(in[1])};
        cd.outputs = out;
        cd.p0 = b->Kp;
        cd.p1 = b->Ki;
        cd.p2 = b->output_min;
        cd.p3 = b->output_max;
        cd.p4 = b->integ;
        cd.p5 = b->Kd;
        cd.p6 = Real{0};   // Python PIDController uses discrete derivative_alpha
        chain.set_pending_continuous(std::move(cd));
        r.ad = [b, s = in[0], m = in[1], d = in[2], o = out[0]](AdTick& c) {
            AdReal ig = c.state("integrator_state", b->integ);
            AdReal dv = c.state("derivative_state", b->deriv);
            AdReal pe = c.state("prev_error", b->prev_error);
            const AdReal kp = c.param("Kp", b->Kp);
            const AdReal ki = c.param("Ki", b->Ki);
            const AdReal kd = c.param("Kd", b->Kd);
            const AdReal al = c.param("alpha", b->alpha);
            const AdReal lo = c.param("output_min", b->output_min);
            const AdReal hi = c.param("output_max", b->output_max);
            const AdReal vs = c.in(s, "setpoint");
            const AdReal vm = c.in(m, "measured");
            const AdReal y = pl_pid(kp, ki, kd, al, lo, hi, &ig, &dv, &pe, vs, vm, c.in(d, "dt"));
            c.state_after("integrator_state", ig);
            c.state_after("derivative_state", dv);
            c.state_after("prev_error", pe);
            c.put(o, y);
        };
    } else if (kind == "sum") {
        // y = sum(w_i * x_i), Python's left-to-right sum from 0.
        auto w = detail::list(p, "weights");
        detail::arity(kind, ni, w.size(), no, 1);
        r.step = [w, in, o = out[0]](ChainContext& c) {
            std::vector<Real> x(in.size());
            for (Size i = 0; i < in.size(); ++i) x[i] = resolve(in[i], c);
            c.put(o, pl_sum(w.data(), x.data(), static_cast<int>(w.size())));
        };
        r.reset = {};   // stateless
        ContinuousBlockDesc cd;
        cd.kind = ContinuousBlockKind::Sum;
        cd.kind_name = "Sum";
        for (const auto& ir : in) cd.inputs.push_back(BlockChain::to_cinput(ir));
        cd.outputs = out;
        cd.vec0 = w;
        chain.set_pending_continuous(std::move(cd));
        r.ad = [w, in, o = out[0]](AdTick& c) {
            std::vector<AdReal> wa(w.size()), x(in.size());
            for (Size i = 0; i < w.size(); ++i) wa[i] = c.param("weights[" + std::to_string(i) + "]", w[i]);
            for (Size i = 0; i < in.size(); ++i) x[i] = c.in(in[i], "inputs[" + std::to_string(i) + "]");
            c.put(o, pl_sum(wa.data(), x.data(), static_cast<int>(w.size())));
        };
    } else if (kind == "signal_mux") {
        // inputs: selector, then the N candidates.
        if (ni < 2 || no != 1) {
            throw ControlGraphBuildError("signal_mux: needs a selector and >= 1 input");
        }
        r.step = [in, o = out[0]](ChainContext& c) {
            // max(0, min(n - 1, int(selector))), int() truncating
            const auto n = static_cast<Real>(in.size() - 1);
            const Real raw = resolve(in[0], c);
            if (!std::isfinite(raw)) {   // Python's int() raises here
                throw std::domain_error("signal_mux: selector is not finite");
            }
            const int idx = pl_mux_index(static_cast<int>(n), raw);
            c.put(o, resolve(in[static_cast<Size>(idx) + 1], c));
        };
        r.reset = {};   // stateless
        ContinuousBlockDesc cd;
        cd.kind = ContinuousBlockKind::SignalMux;
        cd.kind_name = "SignalMux";
        for (const auto& ir : in) cd.inputs.push_back(BlockChain::to_cinput(ir));
        cd.outputs = out;
        chain.set_pending_continuous(std::move(cd));
        r.ad = [in, o = out[0]](AdTick& c) {   // the selector picks; no tangent through it
            const AdReal sel = c.in(in[0], "selector");
            if (!std::isfinite(sel.value())) {
                throw std::domain_error("signal_mux: selector is not finite");
            }
            const int idx = pl_mux_index(static_cast<int>(in.size() - 1), sel.value());
            c.put(o, c.in(in[static_cast<Size>(idx) + 1], "inputs[" + std::to_string(idx) + "]"));
        };
    } else if (kind == "svm") {
        // pulsim.control.SpaceVectorModulator (pl_svm; the kernel
        // add_svm uses the same law since G29).
        detail::arity(kind, ni, 2, no, 3);
        const Real v_dc = param(p, kind, "v_dc");
        r.step = [v_dc, in, out](ChainContext& c) {
            const Real va = resolve(in[0], c);
            Real d[3];
            pl_svm(v_dc, va, resolve(in[1], c), &d[0], &d[1], &d[2]);
            for (Size i = 0; i < 3; ++i) c.put(out[i], d[i]);
        };
        r.reset = {};   // stateless
        ContinuousBlockDesc cd;
        cd.kind = ContinuousBlockKind::SVM;
        cd.kind_name = "SpaceVectorModulator";
        cd.inputs = {BlockChain::to_cinput(in[0]), BlockChain::to_cinput(in[1])};
        cd.outputs = out;
        cd.p1 = v_dc;
        chain.set_pending_continuous(std::move(cd));
        r.ad = [v_dc, in, out](AdTick& c) {
            const AdReal vdc = c.param("v_dc", v_dc);
            const AdReal va = c.in(in[0], "v_alpha");
            const AdReal vb = c.in(in[1], "v_beta");
            AdReal d[3];
            pl_svm(vdc, va, vb, &d[0], &d[1], &d[2]);
            for (Size i = 0; i < 3; ++i) c.put(out[i], d[i]);
        };
    } else if (kind == "clarke" || kind == "inverse_clarke" ||
               kind == "park" || kind == "inverse_park") {
        // pulsim.control.{,Inverse}ClarkeTransform / {,Inverse}ParkTransform
        const bool clarke = kind == "clarke" || kind == "inverse_clarke";
        const bool inv = kind == "inverse_clarke" || kind == "inverse_park";
        detail::arity(kind, ni, 3, no, clarke ? 3 : 2);
        r.step = [clarke, inv, in, out](ChainContext& c) {
            const Real a = resolve(in[0], c);
            const Real b = resolve(in[1], c);
            const Real z = resolve(in[2], c);
            Real y[3] = {0, 0, 0};
            if (clarke && !inv) pl_clarke(a, b, z, &y[0], &y[1], &y[2]);
            else if (clarke) pl_inverse_clarke(a, b, z, &y[0], &y[1], &y[2]);
            else if (!inv) pl_park(a, b, z, &y[0], &y[1]);
            else pl_inverse_park(a, b, z, &y[0], &y[1]);
            for (Size i = 0; i < out.size(); ++i) c.put(out[i], y[i]);
        };
        r.reset = {};   // stateless
        ContinuousBlockDesc cd;
        cd.kind = (clarke && !inv) ? ContinuousBlockKind::Clarke
                : (clarke)        ? ContinuousBlockKind::InverseClarke
                : (!inv)          ? ContinuousBlockKind::Park
                                  : ContinuousBlockKind::InversePark;
        cd.kind_name = (clarke && !inv) ? "ClarkeTransform"
                     : (clarke)        ? "InverseClarkeTransform"
                     : (!inv)          ? "ParkTransform"
                                       : "InverseParkTransform";
        for (const auto& ir : in) cd.inputs.push_back(BlockChain::to_cinput(ir));
        cd.outputs = out;
        chain.set_pending_continuous(std::move(cd));
        r.ad = [clarke, inv, in, out](AdTick& c) {
            const AdReal a = c.in(in[0], "in0");
            const AdReal b = c.in(in[1], "in1");
            const AdReal z = c.in(in[2], "in2");
            AdReal y[3];
            if (clarke && !inv) pl_clarke(a, b, z, &y[0], &y[1], &y[2]);
            else if (clarke) pl_inverse_clarke(a, b, z, &y[0], &y[1], &y[2]);
            else if (!inv) pl_park(a, b, z, &y[0], &y[1]);
            else pl_inverse_park(a, b, z, &y[0], &y[1]);
            for (Size i = 0; i < out.size(); ++i) c.put(out[i], y[i]);
        };
    } else if (kind == "pll") {
        // pulsim.control.PLL: outputs (theta_hat, omega_hat[, freq]),
        // freq = omega_hat / (2*pi) for the three-output form.
        if (ni != 3 || (no != 2 && no != 3)) {
            throw ControlGraphBuildError("pll: expects 3 inputs and 2 or 3 outputs");
        }
        auto b = std::make_shared<PyPll>();
        b->f_nominal = param(p, kind, "f_nominal");
        b->Kp = param(p, kind, "Kp"); b->Ki = param(p, kind, "Ki");
        b->theta = param(p, kind, "theta_hat");
        b->omega = param(p, kind, "omega_hat");
        b->integ = param(p, kind, "integ");
        r.step = [b, in, out](ChainContext& c) {
            const Real va = resolve(in[0], c), vb = resolve(in[1], c);
            pl_pll(b->f_nominal, b->Kp, b->Ki, &b->theta, &b->omega, &b->integ,
                   va, vb, resolve(in[2], c));
            c.put(out[0], b->theta);
            c.put(out[1], b->omega);
            if (out.size() == 3) c.put(out[2], b->omega / (2.0 * 3.141592653589793));
        };
        r.reset = [b] { b->reset(); }; chain.capture(b);
        ContinuousBlockDesc cd;
        cd.kind = ContinuousBlockKind::UnsupportedDiscrete;
        cd.kind_name = "PLL";
        chain.set_pending_continuous(std::move(cd));
        r.ad = [b, in, out](AdTick& c) {
            AdReal th = c.state("theta_hat", b->theta);
            AdReal om = c.state("omega_hat", b->omega);
            AdReal ig = c.state("integ", b->integ);
            const AdReal fn = c.param("f_nominal", b->f_nominal);
            const AdReal kp = c.param("Kp", b->Kp);
            const AdReal ki = c.param("Ki", b->Ki);
            const AdReal va = c.in(in[0], "v_alpha");
            const AdReal vb = c.in(in[1], "v_beta");
            pl_pll(fn, kp, ki, &th, &om, &ig, va, vb, c.in(in[2], "dt"));
            c.state_after("theta_hat", th);
            c.state_after("omega_hat", om);
            c.state_after("integ", ig);
            c.put(out[0], th);
            c.put(out[1], om);
            if (out.size() == 3) c.put(out[2], om / (2.0 * 3.141592653589793));
        };
    } else if (kind == "signal_demux") {
        detail::arity(kind, ni, 1, no, static_cast<Size>(param(p, kind, "n_outputs")));
        r.step = [x = in[0], out](ChainContext& c) {
            const Real v = resolve(x, c);
            for (Index o : out) c.put(o, v);
        };
        r.reset = {};   // stateless
        ContinuousBlockDesc cd;
        cd.kind = ContinuousBlockKind::SignalDemux;
        cd.kind_name = "SignalDemux";
        cd.inputs = {BlockChain::to_cinput(in[0])};
        cd.outputs = out;
        chain.set_pending_continuous(std::move(cd));
        r.ad = [x = in[0], out](AdTick& c) {
            const AdReal v = c.in(x, "x");
            for (Index o : out) c.put(o, v);
        };
    } else {
        throw ControlGraphBuildError("control graph: unknown block kind '" + kind + "'");
    }
    return r;
}

}  // namespace pulsim::blockchain
