// SPDX-License-Identifier: MIT
//
// Pulsim — BlockChain adapter factories.
//
// One `make_<block>_step()` factory per POD block in `blocks.hpp`.
// Each factory resolves the block's inputs and outputs to slots on
// `chain` (recording its reads and writes for the schedule) and
// returns a `BlockStepFn` (closure) that resolves the inputs, calls
// the POD's `update(...)` and writes the result(s) to the output slots.
// Every input of these blocks is direct feedthrough: `update` computes
// the output from this evaluation's input (the stateful ones advance
// their state in the same call).
//
// The POD block is held by `std::shared_ptr` so the closure can
// outlive the call stack that built it. The closure also holds a
// matching reset closure (registered alongside the step closure in
// `BlockChain`) so `chain.reset()` resets every block in one pass.

#pragma once

#include "pulsim/blockchain/blocks.hpp"
#include "pulsim/blockchain/chain.hpp"

#include <memory>
#include <string>
#include <utility>

namespace pulsim::blockchain {

// =============================================================================
// Helper — small wrapper that returns both the step + reset closures
// =============================================================================

struct StepResetPair {
    BlockStepFn step;
    BlockResetFn reset;
    BlockStepFn update{};   // phase-2 state transition (non-feedthrough blocks)
    BlockAdFn ad{};         // the law on the AD scalar (tick_jacobian), may be empty
};


// =============================================================================
// Math blocks
// =============================================================================

inline StepResetPair make_gain_step(BlockChain& chain, std::shared_ptr<Gain> blk,
                                        InputRef x,
                                        std::string out_channel) {
    const InputRef xr = chain.in(std::move(x));
    const Index o = chain.out(out_channel);
    auto step = [blk, x = xr, out_channel = o]
                   (ChainContext& ctx) {
        ctx.put(out_channel, blk->update(resolve(x, ctx)));
    };
    auto ad = [blk, xr, o](AdTick& c) {
        const AdReal k = c.param("k", blk->k);
        c.put(o, pl_gain(k, c.in(xr, "x")));
    };
    chain.capture(blk);
    ContinuousBlockDesc cd;
    cd.kind = ContinuousBlockKind::Gain;
    cd.kind_name = "Gain";
    cd.inputs = {BlockChain::to_cinput(xr)};
    cd.outputs = {o};
    cd.p0 = blk->k;
    chain.set_pending_continuous(std::move(cd));
    auto reset = [blk]() { blk->reset(); };
    return {std::move(step), std::move(reset), {}, std::move(ad)};
}

inline StepResetPair make_subtract_step(BlockChain& chain, std::shared_ptr<Subtract> blk,
                                            InputRef a, InputRef b,
                                            std::string out_channel) {
    const InputRef ar = chain.in(std::move(a));
    const InputRef br = chain.in(std::move(b));
    const Index o = chain.out(out_channel);
    auto step = [blk, a = ar, b = br, out_channel = o]
                   (ChainContext& ctx) {
        ctx.put(out_channel, blk->update(resolve(a, ctx), resolve(b, ctx)));
    };
    auto ad = [ar, br, o](AdTick& c) {
        const AdReal va = c.in(ar, "a");
        c.put(o, pl_subtract(va, c.in(br, "b")));
    };
    chain.capture(blk);
    ContinuousBlockDesc cd;
    cd.kind = ContinuousBlockKind::Subtract;
    cd.kind_name = "Subtract";
    cd.inputs = {BlockChain::to_cinput(ar), BlockChain::to_cinput(br)};
    cd.outputs = {o};
    chain.set_pending_continuous(std::move(cd));
    auto reset = [blk]() { blk->reset(); };
    return {std::move(step), std::move(reset), {}, std::move(ad)};
}

inline StepResetPair make_sum_step(BlockChain& chain, std::shared_ptr<Sum> blk,
                                       InputRef a, InputRef b, InputRef c,
                                       std::string out_channel) {
    const InputRef ar = chain.in(std::move(a));
    const InputRef br = chain.in(std::move(b));
    const InputRef cr = chain.in(std::move(c));
    const Index o = chain.out(out_channel);
    auto step = [blk, a = ar, b = br, c = cr, out_channel = o]
                   (ChainContext& ctx) {
        ctx.put(out_channel, blk->update( resolve(a, ctx), resolve(b, ctx), resolve(c, ctx)));
    };
    chain.capture(blk);
    ContinuousBlockDesc cd;
    cd.kind = ContinuousBlockKind::Sum;
    cd.kind_name = "Sum";
    cd.inputs = {BlockChain::to_cinput(ar), BlockChain::to_cinput(br), BlockChain::to_cinput(cr)};
    cd.outputs = {o};
    cd.vec0 = {blk->w0, blk->w1, blk->w2};
    chain.set_pending_continuous(std::move(cd));
    auto reset = [blk]() { blk->reset(); };
    return {std::move(step), std::move(reset)};
}

inline StepResetPair make_math_block_step(BlockChain& chain, std::shared_ptr<MathBlock> blk,
                                              InputRef a, InputRef b,
                                              std::string out_channel) {
    const InputRef ar = chain.in(std::move(a));
    const InputRef br = chain.in(std::move(b));
    const Index o = chain.out(out_channel);
    auto step = [blk, a = ar, b = br, out_channel = o]
                   (ChainContext& ctx) {
        ctx.put(out_channel, blk->update(resolve(a, ctx), resolve(b, ctx)));
    };
    chain.capture(blk);
    ContinuousBlockDesc cd;
    cd.kind = ContinuousBlockKind::Math;
    cd.kind_name = "MathBlock";
    cd.inputs = {BlockChain::to_cinput(ar), BlockChain::to_cinput(br)};
    cd.outputs = {o};
    cd.p0 = static_cast<Real>(static_cast<int>(blk->op));
    chain.set_pending_continuous(std::move(cd));
    auto reset = [blk]() { blk->reset(); };
    return {std::move(step), std::move(reset)};
}


// =============================================================================
// Control blocks
// =============================================================================

inline StepResetPair make_pi_controller_step(BlockChain& chain,
    std::shared_ptr<PIController> blk,
    InputRef setpoint, InputRef measured, InputRef dt_ref,
    std::string out_channel) {

    const InputRef sr = chain.in(std::move(setpoint));
    const InputRef mr = chain.in(std::move(measured));
    const InputRef dr = chain.in(std::move(dt_ref));
    const Index o = chain.out(out_channel);
    auto step = [blk, setpoint = sr, measured = mr, dt_ref = dr, out_channel = o]
                   (ChainContext& ctx) {
        ctx.put(out_channel, blk->update( resolve(setpoint, ctx), resolve(measured, ctx), resolve(dt_ref, ctx)));
        // the clamp reads a NaN integrator as its upper limit: refused at the tick it happens
        if (!std::isfinite(blk->integral)) [[unlikely]] {
            throw events::NonFiniteControlError("", "", ctx.t, blk->integral, "integrator state");
        }
    };
    // pulsim.control.PIController's names (integrator_state, prev_error)
    auto ad = [blk, sr, mr, dr, o](AdTick& c) {
        AdReal integ = c.state("integrator_state", blk->integral);
        AdReal prev = c.state("prev_error", blk->prev_error);
        const AdReal kp = c.param("Kp", blk->Kp);
        const AdReal ki = c.param("Ki", blk->Ki);
        const AdReal lo = c.param("output_min", blk->output_min);
        const AdReal hi = c.param("output_max", blk->output_max);
        const AdReal sp = c.in(sr, "setpoint");
        const AdReal m = c.in(mr, "measured");
        const AdReal u = pl_pi(kp, ki, lo, hi, &integ, &prev, sp, m, c.in(dr, "dt"));
        c.state_after("integrator_state", integ);
        c.state_after("prev_error", prev);
        c.put(o, u);
    };
    chain.capture(blk);
    ContinuousBlockDesc cd;
    cd.kind = ContinuousBlockKind::PIController;
    cd.kind_name = "PIController";
    cd.inputs = {BlockChain::to_cinput(sr), BlockChain::to_cinput(mr)};
    cd.outputs = {o};
    cd.p0 = blk->Kp;
    cd.p1 = blk->Ki;
    cd.p2 = blk->output_min;
    cd.p3 = blk->output_max;
    cd.p4 = blk->integral;
    chain.set_pending_continuous(std::move(cd));
    auto reset = [blk]() { blk->reset(); };
    return {std::move(step), std::move(reset), {}, std::move(ad)};
}

inline StepResetPair make_pid_controller_step(BlockChain& chain,
    std::shared_ptr<PIDController> blk,
    InputRef setpoint, InputRef measured, InputRef dt_ref,
    std::string out_channel) {

    const InputRef sr = chain.in(std::move(setpoint));
    const InputRef mr = chain.in(std::move(measured));
    const InputRef dr = chain.in(std::move(dt_ref));
    const Index o = chain.out(out_channel);
    auto step = [blk, setpoint = sr, measured = mr, dt_ref = dr, out_channel = o]
                   (ChainContext& ctx) {
        ctx.put(out_channel, blk->update( resolve(setpoint, ctx), resolve(measured, ctx), resolve(dt_ref, ctx)));
        // the clamp reads a NaN integrator as its upper limit: refused at the tick it happens
        if (!std::isfinite(blk->integral)) [[unlikely]] {
            throw events::NonFiniteControlError("", "", ctx.t, blk->integral, "integrator state");
        }
    };
    chain.capture(blk);
    ContinuousBlockDesc cd;
    cd.kind = ContinuousBlockKind::PIDController;
    cd.kind_name = "PIDController";
    cd.inputs = {BlockChain::to_cinput(sr), BlockChain::to_cinput(mr)};
    cd.outputs = {o};
    cd.p0 = blk->Kp;
    cd.p1 = blk->Ki;
    cd.p2 = blk->output_min;
    cd.p3 = blk->output_max;
    cd.p4 = blk->integral;
    cd.p5 = blk->Kd;
    cd.p6 = blk->tau_d;
    chain.set_pending_continuous(std::move(cd));
    auto reset = [blk]() { blk->reset(); };
    return {std::move(step), std::move(reset)};
}

inline StepResetPair make_first_order_lpf_step(BlockChain& chain,
    std::shared_ptr<FirstOrderLowPass> blk,
    InputRef input_value, InputRef dt_ref,
    std::string out_channel) {

    const InputRef ir = chain.in(std::move(input_value));
    const InputRef dr = chain.in(std::move(dt_ref));
    const Index o = chain.out(out_channel);
    auto step = [blk, input_value = ir, dt_ref = dr, out_channel = o]
                   (ChainContext& ctx) {
        ctx.put(out_channel, blk->update( resolve(input_value, ctx), resolve(dt_ref, ctx)));
    };
    chain.capture(blk);
    ContinuousBlockDesc cd;
    cd.kind = ContinuousBlockKind::FirstOrderLowPass;
    cd.kind_name = "FirstOrderLowPass";
    cd.inputs = {BlockChain::to_cinput(ir)};
    cd.outputs = {o};
    cd.p0 = blk->tau;
    cd.p4 = blk->y;
    chain.set_pending_continuous(std::move(cd));
    auto reset = [blk]() { blk->reset(); };
    return {std::move(step), std::move(reset)};
}

inline StepResetPair make_integrator_step(BlockChain& chain,
    std::shared_ptr<Integrator> blk,
    InputRef x, InputRef dt_ref,
    std::string out_channel) {

    const InputRef xr = chain.in(std::move(x));
    const InputRef dr = chain.in(std::move(dt_ref));
    const Index o = chain.out(out_channel);
    auto step = [blk, x = xr, dt_ref = dr, out_channel = o]
                   (ChainContext& ctx) {
        ctx.put(out_channel, blk->update( resolve(x, ctx), resolve(dt_ref, ctx)));
    };
    chain.capture(blk);
    ContinuousBlockDesc cd;
    cd.kind = ContinuousBlockKind::Integrator;
    cd.kind_name = "Integrator";
    cd.inputs = {BlockChain::to_cinput(xr)};
    cd.outputs = {o};
    cd.p0 = blk->gain;
    cd.p1 = blk->output_min;
    cd.p2 = blk->output_max;
    cd.p4 = blk->y;
    chain.set_pending_continuous(std::move(cd));
    auto reset = [blk]() { blk->reset(); };
    return {std::move(step), std::move(reset)};
}

inline StepResetPair make_differentiator_step(BlockChain& chain,
    std::shared_ptr<Differentiator> blk,
    InputRef x, InputRef dt_ref,
    std::string out_channel) {

    auto step = [blk, x = chain.in(std::move(x)), dt_ref = chain.in(std::move(dt_ref)),
                    out_channel = chain.out(out_channel)]
                   (ChainContext& ctx) {
        ctx.put(out_channel, blk->update( resolve(x, ctx), resolve(dt_ref, ctx)));
    };
    chain.capture(blk);
    ContinuousBlockDesc cd;
    cd.kind = ContinuousBlockKind::UnsupportedDiscrete;
    cd.kind_name = "Differentiator";
    chain.set_pending_continuous(std::move(cd));
    auto reset = [blk]() { blk->reset(); };
    return {std::move(step), std::move(reset)};
}

inline StepResetPair make_limiter_step(BlockChain& chain, std::shared_ptr<Limiter> blk,
                                           InputRef x,
                                           std::string out_channel) {
    const InputRef xr = chain.in(std::move(x));
    const Index o = chain.out(out_channel);
    auto step = [blk, x = xr, out_channel = o]
                   (ChainContext& ctx) {
        ctx.put(out_channel, blk->update(resolve(x, ctx)));
    };
    auto ad = [blk, xr, o](AdTick& c) {   // pulsim.control.Limiter's names
        const AdReal lo = c.param("output_min", blk->min_v);
        const AdReal hi = c.param("output_max", blk->max_v);
        c.put(o, pl_limiter(lo, hi, c.in(xr, "x")));
    };
    chain.capture(blk);
    ContinuousBlockDesc cd;
    cd.kind = ContinuousBlockKind::Limiter;
    cd.kind_name = "Limiter";
    cd.inputs = {BlockChain::to_cinput(xr)};
    cd.outputs = {o};
    cd.p0 = blk->min_v;
    cd.p1 = blk->max_v;
    chain.set_pending_continuous(std::move(cd));
    auto reset = [blk]() { blk->reset(); };
    return {std::move(step), std::move(reset), {}, std::move(ad)};
}

inline StepResetPair make_moving_average_step(BlockChain& chain,
    std::shared_ptr<MovingAverageFilter> blk,
    InputRef x,
    std::string out_channel) {

    auto step = [blk, x = chain.in(std::move(x)),
                    out_channel = chain.out(out_channel)]
                   (ChainContext& ctx) {
        ctx.put(out_channel, blk->update(resolve(x, ctx)));
    };
    chain.capture(blk);
    ContinuousBlockDesc cd;
    cd.kind = ContinuousBlockKind::UnsupportedDiscrete;
    cd.kind_name = "MovingAverageFilter";
    chain.set_pending_continuous(std::move(cd));
    auto reset = [blk]() { blk->reset(); };
    return {std::move(step), std::move(reset)};
}


// =============================================================================
// Modulation
// =============================================================================

inline StepResetPair make_pwm_generator_step(BlockChain& chain,
    std::shared_ptr<PwmGenerator> blk,
    InputRef duty, InputRef t_ref,
    std::string out_channel) {

    auto step = [blk, duty = chain.in(std::move(duty)), t_ref = chain.in(std::move(t_ref)),
                    out_channel = chain.out(out_channel)]
                   (ChainContext& ctx) {
        ctx.put(out_channel, blk->update( resolve(duty, ctx), resolve(t_ref, ctx)));
    };
    chain.capture(blk);
    ContinuousBlockDesc cd;
    cd.kind = ContinuousBlockKind::UnsupportedDiscrete;
    cd.kind_name = "PwmGenerator";
    chain.set_pending_continuous(std::move(cd));
    auto reset = [blk]() { blk->reset(); };
    return {std::move(step), std::move(reset)};
}

inline StepResetPair make_svm_step(BlockChain& chain, std::shared_ptr<SpaceVectorModulator> blk,
                                       InputRef v_alpha, InputRef v_beta,
                                       std::string da_channel,
                                       std::string db_channel,
                                       std::string dc_channel) {
    const InputRef va = chain.in(std::move(v_alpha));
    const InputRef vb = chain.in(std::move(v_beta));
    const Index oa = chain.out(da_channel);
    const Index ob = chain.out(db_channel);
    const Index oc = chain.out(dc_channel);
    auto step = [blk, v_alpha = va, v_beta = vb,
                    da_channel = oa, db_channel = ob, dc_channel = oc]
                   (ChainContext& ctx) {
        auto o = blk->update(resolve(v_alpha, ctx),
                                  resolve(v_beta, ctx));
        ctx.put(da_channel, o.da);
        ctx.put(db_channel, o.db);
        ctx.put(dc_channel, o.dc);
    };
    chain.capture(blk);
    ContinuousBlockDesc cd;
    cd.kind = ContinuousBlockKind::SVM;
    cd.kind_name = "SpaceVectorModulator";
    cd.inputs = {BlockChain::to_cinput(va), BlockChain::to_cinput(vb)};
    cd.outputs = {oa, ob, oc};
    cd.p1 = blk->v_dc;
    chain.set_pending_continuous(std::move(cd));
    auto reset = [blk]() { blk->reset(); };
    return {std::move(step), std::move(reset)};
}


// =============================================================================
// Transforms — multi-output
// =============================================================================

inline StepResetPair make_clarke_step(BlockChain& chain, std::shared_ptr<ClarkeTransform> blk,
                                          InputRef a, InputRef b, InputRef c,
                                          std::string alpha_channel,
                                          std::string beta_channel,
                                          std::string zero_channel) {
    const InputRef ar = chain.in(std::move(a));
    const InputRef br = chain.in(std::move(b));
    const InputRef cr = chain.in(std::move(c));
    const Index o0 = chain.out(alpha_channel);
    const Index o1 = chain.out(beta_channel);
    const Index o2 = chain.out(zero_channel);
    auto step = [blk, a = ar, b = br, c = cr,
                    alpha_channel = o0, beta_channel = o1, zero_channel = o2]
                   (ChainContext& ctx) {
        auto o = blk->update(resolve(a, ctx), resolve(b, ctx),
                                 resolve(c, ctx));
        ctx.put(alpha_channel, o.alpha);
        ctx.put(beta_channel, o.beta);
        ctx.put(zero_channel, o.zero);
    };
    chain.capture(blk);
    ContinuousBlockDesc cd;
    cd.kind = ContinuousBlockKind::Clarke;
    cd.kind_name = "ClarkeTransform";
    cd.inputs = {BlockChain::to_cinput(ar), BlockChain::to_cinput(br), BlockChain::to_cinput(cr)};
    cd.outputs = {o0, o1, o2};
    chain.set_pending_continuous(std::move(cd));
    auto reset = [blk]() { blk->reset(); };
    return {std::move(step), std::move(reset)};
}

inline StepResetPair make_inverse_clarke_step(BlockChain& chain,
    std::shared_ptr<InverseClarkeTransform> blk,
    InputRef alpha, InputRef beta, InputRef zero,
    std::string a_channel, std::string b_channel, std::string c_channel) {
    const InputRef ar = chain.in(std::move(alpha));
    const InputRef br = chain.in(std::move(beta));
    const InputRef zr = chain.in(std::move(zero));
    const Index o0 = chain.out(a_channel);
    const Index o1 = chain.out(b_channel);
    const Index o2 = chain.out(c_channel);
    auto step = [blk, alpha = ar, beta = br, zero = zr,
                    a_channel = o0, b_channel = o1, c_channel = o2]
                   (ChainContext& ctx) {
        auto o = blk->update(resolve(alpha, ctx), resolve(beta, ctx),
                                 resolve(zero, ctx));
        ctx.put(a_channel, o.a);
        ctx.put(b_channel, o.b);
        ctx.put(c_channel, o.c);
    };
    chain.capture(blk);
    ContinuousBlockDesc cd;
    cd.kind = ContinuousBlockKind::InverseClarke;
    cd.kind_name = "InverseClarkeTransform";
    cd.inputs = {BlockChain::to_cinput(ar), BlockChain::to_cinput(br), BlockChain::to_cinput(zr)};
    cd.outputs = {o0, o1, o2};
    chain.set_pending_continuous(std::move(cd));
    auto reset = [blk]() { blk->reset(); };
    return {std::move(step), std::move(reset)};
}

inline StepResetPair make_park_step(BlockChain& chain, std::shared_ptr<ParkTransform> blk,
                                        InputRef alpha, InputRef beta,
                                        InputRef theta,
                                        std::string d_channel,
                                        std::string q_channel) {
    const InputRef ar = chain.in(std::move(alpha));
    const InputRef br = chain.in(std::move(beta));
    const InputRef tr = chain.in(std::move(theta));
    const Index o0 = chain.out(d_channel);
    const Index o1 = chain.out(q_channel);
    auto step = [blk, alpha = ar, beta = br, theta = tr,
                    d_channel = o0, q_channel = o1]
                   (ChainContext& ctx) {
        auto o = blk->update(resolve(alpha, ctx), resolve(beta, ctx),
                                 resolve(theta, ctx));
        ctx.put(d_channel, o.d);
        ctx.put(q_channel, o.q);
    };
    chain.capture(blk);
    ContinuousBlockDesc cd;
    cd.kind = ContinuousBlockKind::Park;
    cd.kind_name = "ParkTransform";
    cd.inputs = {BlockChain::to_cinput(ar), BlockChain::to_cinput(br), BlockChain::to_cinput(tr)};
    cd.outputs = {o0, o1};
    chain.set_pending_continuous(std::move(cd));
    auto reset = [blk]() { blk->reset(); };
    return {std::move(step), std::move(reset)};
}

inline StepResetPair make_inverse_park_step(BlockChain& chain,
    std::shared_ptr<InverseParkTransform> blk,
    InputRef d, InputRef q, InputRef theta,
    std::string alpha_channel, std::string beta_channel) {
    const InputRef dr = chain.in(std::move(d));
    const InputRef qr = chain.in(std::move(q));
    const InputRef tr = chain.in(std::move(theta));
    const Index o0 = chain.out(alpha_channel);
    const Index o1 = chain.out(beta_channel);
    auto step = [blk, d = dr, q = qr, theta = tr,
                    alpha_channel = o0, beta_channel = o1]
                   (ChainContext& ctx) {
        auto o = blk->update(resolve(d, ctx), resolve(q, ctx),
                                 resolve(theta, ctx));
        ctx.put(alpha_channel, o.alpha);
        ctx.put(beta_channel, o.beta);
    };
    chain.capture(blk);
    ContinuousBlockDesc cd;
    cd.kind = ContinuousBlockKind::InversePark;
    cd.kind_name = "InverseParkTransform";
    cd.inputs = {BlockChain::to_cinput(dr), BlockChain::to_cinput(qr), BlockChain::to_cinput(tr)};
    cd.outputs = {o0, o1};
    chain.set_pending_continuous(std::move(cd));
    auto reset = [blk]() { blk->reset(); };
    return {std::move(step), std::move(reset)};
}


// =============================================================================
// Synchronization
// =============================================================================

inline StepResetPair make_pll_step(BlockChain& chain, std::shared_ptr<PLL> blk,
                                       InputRef v_alpha, InputRef v_beta,
                                       InputRef dt_ref,
                                       std::string theta_channel,
                                       std::string omega_channel,
                                       std::string freq_channel) {
    auto step = [blk, v_alpha = chain.in(std::move(v_alpha)),
                    v_beta = chain.in(std::move(v_beta)),
                    dt_ref = chain.in(std::move(dt_ref)),
                    theta_channel = chain.out(theta_channel),
                    omega_channel = chain.out(omega_channel),
                    freq_channel = chain.out(freq_channel)]
                   (ChainContext& ctx) {
        auto o = blk->update(resolve(v_alpha, ctx), resolve(v_beta, ctx),
                                 resolve(dt_ref, ctx));
        ctx.put(theta_channel, o.theta);
        ctx.put(omega_channel, o.omega);
        ctx.put(freq_channel, o.freq);
    };
    chain.capture(blk);
    ContinuousBlockDesc cd;
    cd.kind = ContinuousBlockKind::UnsupportedDiscrete;
    cd.kind_name = "PLL";
    chain.set_pending_continuous(std::move(cd));
    auto reset = [blk]() { blk->reset(); };
    return {std::move(step), std::move(reset)};
}

}  // namespace pulsim::blockchain
