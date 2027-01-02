"""End-to-end tests for Continuous-rate control graphs (Tasks 7.1–7.4).

Verifies:
- Continuous subgraph build-time refusals (discrete blocks, algebraic loops,
  export_c refusal).
- Continuous PI (Kp=1, Ki=2000 s^-1) on RC (tau=1 ms) oracle:
  v(0.5 ms) = 0.467719269784, v(1 ms) = 0.801233889654 within 1e-9 on exact,
  1e-6 on trbdf2 (rtol=1e-8), and >= 50x 2nd-order convergence on fixed pwl.
- Continuous Comparator Gate hysteresis current control of RL (10 V, 1 Ohm,
  1 mH, band 5 A ± 0.5 A): rise/fall time 200.6707 us within 1e-9 s and ripple
  1.000 A within 1e-9 on exact/dsed; trbdf2 accuracy; pwl refusal by name.
- Piecewise-affine blocks (Limiter, LookupTable1D, saturating PIController)
  locate breakpoint transitions on dsed and trbdf2; non-PWA continuous blocks
  are refused on dsed and auto-route cleanly to trbdf2 under engine='auto'.
- Snapshot & pickle resume for continuous control graphs.
"""

from __future__ import annotations

import math
import pickle

import numpy as np
import pytest

import pulsim as p


def _pi_rc_chain(Kp: float = 1.0, Ki: float = 2000.0,
                 out_min: float = -1e30, out_max: float = 1e30):
    b = p.CircuitBuilder()
    b.add_resistor("R", "u", "vout", 1000.0)
    b.add_capacitor("C", "vout", "gnd", 1e-6)  # tau = 1 ms

    ch = p.MixedDomainBlockChain(rate=p.Rate.continuous())
    ch.add("pi", p.PIController(Kp=Kp, Ki=Ki, output_min=out_min, output_max=out_max),
           inputs=dict(setpoint=1.0, measured="vout"),
           output="u_cmd")
    ch.drive_source(b, "u_cmd", ("v", "u", "gnd"))
    obs = ch.make_step_observer(b)
    return b, ch, obs


def _rl_hysteresis():
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "in", "gnd", 10.0)
    b.add_switch("S1", "in", "sw", 1e8, 1e-12)
    b.add_diode("D1", "gnd", "sw", 1e8, 1e-12)
    b.add_resistor("R", "sw", "n1", 1.0)
    b.add_inductor("L", "n1", "gnd", 1e-3)

    ch = p.MixedDomainBlockChain(rate=p.Continuous)
    ch.add("cmp", p.Comparator(threshold=5.0, hysteresis=1.0,
                               output_high=0.0, output_low=1.0, state=False),
           inputs=dict(input_value="current:L"),
           output="gate")
    obs = ch.make_step_observer(b)
    gate = ch.gate(b, {"gate": "S1"})
    return b, ch, obs, gate


def test_continuous_build_refusals_and_export_c():
    b = p.CircuitBuilder()
    b.add_resistor("R", "a", "gnd", 1.0)

    for name, blk, inputs in [
        ("delay_bad", p.DelayBlock(samples=1), dict(x="a")),
        ("ema_bad", p.MovingAverageFilter(alpha=0.8), dict(input_value="a")),
        ("sh_bad", p.SampleHold(sample_period=1e-4), dict(input_value="a", t="time")),
        ("fsm_bad", p.StateMachine(), dict(trigger="a")),
        ("py_bad", p.PythonBlock(lambda x: x), dict(x="a")),
    ]:
        ch = p.MixedDomainBlockChain(rate=p.Rate.continuous())
        ch.add(name, blk, inputs=inputs, output="y")
        with pytest.raises(p.ControlGraphBuildError, match=name):
            ch.make_step_observer(b)

    # Algebraic loop in continuous feedthrough blocks
    loop = p.MixedDomainBlockChain(rate=p.Rate.continuous())
    loop.add("g_one", p.Gain(k=2.0), inputs=dict(x="channel:b"), output="a")
    loop.add("g_two", p.Gain(k=0.5), inputs=dict(x="channel:a"), output="b")
    with pytest.raises(p.ControlGraphBuildError, match="g_one"):
        loop.make_step_observer(b)

    # export_c must refuse continuous graphs naming the block
    b2, ch2, _obs = _pi_rc_chain()
    with pytest.raises(p.ControlGraphBuildError, match="pi"):
        p.export_c(ch2, b2, outputs="u_cmd")


def test_continuous_pi_rc_oracle():
    # Closed form: v(t) = 1 - exp(-1000*t) * cos(1000*t)
    oracle_05 = 0.467719269784
    oracle_10 = 0.801233889654

    # 1. Exact engine (dsed) within 1e-9
    b, ch, obs = _pi_rc_chain()
    res1 = p.simulate(b, 0.5e-3, engine="exact", step_observer=obs, rtol=1e-10, atol=1e-12)
    v_05 = float(res1.v("vout")[-1])
    assert abs(v_05 - oracle_05) < 1e-9

    ch.reset()
    res2 = p.simulate(b, 1.0e-3, engine="exact", step_observer=obs, rtol=1e-10, atol=1e-12)
    v_10 = float(res2.v("vout")[-1])
    assert abs(v_10 - oracle_10) < 1e-9

    # 2. TR-BDF2 at rtol=1e-8 and engine='auto' within 1e-6
    for eng in ("trbdf2", "auto"):
        b, ch, obs = _pi_rc_chain()
        rt1 = p.simulate(b, 0.5e-3, engine=eng, step_observer=obs, rtol=1e-8, atol=1e-12)
        assert abs(float(rt1.v("vout")[-1]) - oracle_05) < 1e-6
        ch.reset()
        rt2 = p.simulate(b, 1.0e-3, engine=eng, step_observer=obs, rtol=1e-8, atol=1e-12)
        assert abs(float(rt2.v("vout")[-1]) - oracle_10) < 1e-6

    # 3. Fixed-step pwl with discontinuity_restart=True: 2nd-order convergence (>= 50x)
    errs = []
    for dt in (1e-6, 1e-7):
        b_pwl, ch_pwl, obs_pwl = _pi_rc_chain()
        rp = p.simulate(b_pwl, 1.0e-3, dt=dt, engine="pwl",
                        discontinuity_restart=True, step_observer=obs_pwl)
        errs.append(abs(float(rp.v("vout")[-1]) - oracle_10))
    assert errs[1] > 0.0
    assert errs[0] / errs[1] >= 50.0


def test_hysteresis_rl_oracle_and_pwl_refusal():
    tau = 1e-3
    t_half_oracle = -tau * math.log(4.5 / 5.5)  # 200.67069546215124 us

    # Exact engine (dsed): rise/fall time within 1e-9 s and ripple 1.000 A within 1e-9
    b, ch, obs, gate = _rl_hysteresis()
    res = p.simulate(b, 3.0e-3, engine="exact", step_observer=obs, switch_fn=gate,
                     rtol=1e-9, atol=1e-12)
    t = np.asarray(res.times, dtype=float)
    s1_idx = int(b.switch_index_of("S1"))
    sw = np.asarray([row[s1_idx] for row in res.switch_states], dtype=bool)
    edges = np.where(sw[1:] != sw[:-1])[0] + 1
    assert len(edges) >= 4
    t_fall = float(t[edges[1]] - t[edges[0]])
    t_rise = float(t[edges[2]] - t[edges[1]])
    assert abs(t_fall - t_half_oracle) < 1e-9
    assert abs(t_rise - t_half_oracle) < 1e-9

    i_L = np.asarray(res.i("L"), dtype=float)
    steady = i_L[edges[0]:]
    assert abs((float(np.max(steady)) - float(np.min(steady))) - 1.0) < 1e-9

    # TR-BDF2 engine: matches period and ripple accurately
    b2, ch2, obs2, gate2 = _rl_hysteresis()
    rt = p.simulate(b2, 2.5e-3, engine="trbdf2", step_observer=obs2, switch_fn=gate2,
                    rtol=1e-8, atol=1e-11)
    t2 = np.asarray(rt.times, dtype=float)
    sw2 = np.asarray([row[s1_idx] for row in rt.switch_states], dtype=bool)
    edges2 = np.where(sw2[1:] != sw2[:-1])[0] + 1
    assert len(edges2) >= 4
    assert abs((t2[edges2[1]] - t2[edges2[0]]) - t_half_oracle) < 1e-7
    assert abs((t2[edges2[2]] - t2[edges2[1]]) - t_half_oracle) < 1e-7
    steady2 = np.asarray(rt.i("L"), dtype=float)[edges2[0]:]
    assert abs((float(np.max(steady2)) - float(np.min(steady2))) - 1.0) < 1e-5

    # Fixed-step pwl refuses continuous Comparator gate by name
    b3, ch3, obs3, gate3 = _rl_hysteresis()
    with pytest.raises(p.UnsupportedError, match="cmp"):
        p.simulate(b3, 1e-4, dt=1e-6, engine="pwl",
                   step_observer=obs3, switch_fn=gate3)


def test_piecewise_affine_events_and_nonlinear_routing():
    # 1. Saturating PI crosses limit and matches between exact and trbdf2
    b1, ch1, obs1 = _pi_rc_chain(Kp=2.0, Ki=4000.0, out_min=-5.0, out_max=1.2)
    r_exact = p.simulate(b1, 2.0e-3, engine="exact", step_observer=obs1,
                         rtol=1e-9, atol=1e-12)
    b2, ch2, obs2 = _pi_rc_chain(Kp=2.0, Ki=4000.0, out_min=-5.0, out_max=1.2)
    r_tb = p.simulate(b2, 2.0e-3, engine="trbdf2", step_observer=obs2,
                      rtol=1e-8, atol=1e-12)
    assert abs(float(r_exact.v("vout")[-1]) - float(r_tb.v("vout")[-1])) < 1e-6

    # 2. Limiter + LookupTable1D piecewise-affine cascade
    def make_pwa():
        bb = p.CircuitBuilder()
        bb.add_resistor("R", "u", "vout", 1000.0)
        bb.add_capacitor("C", "vout", "gnd", 1e-6)
        cc = p.MixedDomainBlockChain(rate=p.Rate.continuous())
        cc.add("pi", p.PIController(Kp=0.0, Ki=2000.0, output_min=-100.0, output_max=100.0),
               inputs=dict(setpoint=2.0, measured="vout"), output="raw")
        cc.add("lut", p.LookupTable1D(xs=(0.0, 0.5, 2.0), ys=(0.0, 1.0, 2.5)),
               inputs=dict(x="channel:raw"), output="shaped")
        cc.add("lim", p.Limiter(output_min=-1.0, output_max=1.2),
               inputs=dict(x="channel:shaped"), output="u_cmd")
        cc.drive_source(bb, "u_cmd", ("v", "u", "gnd"))
        oo = cc.make_step_observer(bb)
        return bb, cc, oo

    bp1, cp1, op1 = make_pwa()
    re_pwa = p.simulate(bp1, 1.0e-3, engine="exact", step_observer=op1,
                        rtol=1e-9, atol=1e-12)
    bp2, cp2, op2 = make_pwa()
    rt_pwa = p.simulate(bp2, 1.0e-3, engine="trbdf2", step_observer=op2,
                        rtol=1e-8, atol=1e-12)
    assert abs(float(re_pwa.v("vout")[-1]) - float(rt_pwa.v("vout")[-1])) < 1e-6

    # 3. Non-PWA continuous block (MathBlock pow2): refused on exact, auto-routes to trbdf2
    bn = p.CircuitBuilder()
    bn.add_resistor("R", "u", "vout", 1000.0)
    bn.add_capacitor("C", "vout", "gnd", 1e-6)
    cn = p.MixedDomainBlockChain(rate=p.Rate.continuous())
    cn.add("pi", p.PIController(Kp=1.0, Ki=500.0, output_min=-10.0, output_max=10.0),
           inputs=dict(setpoint=1.0, measured="vout"), output="raw")
    cn.add("sq_nl", p.MathBlock(op="pow2"),
           inputs=dict(a="channel:raw", b=0.0), output="u_cmd")
    cn.drive_source(bn, "u_cmd", ("v", "u", "gnd"))
    on = cn.make_step_observer(bn)
    with pytest.raises(p.UnsupportedError, match="sq_nl"):
        p.simulate(bn, 1e-3, engine="exact", step_observer=on)
    res_auto = p.simulate(bn, 1e-3, engine="auto", step_observer=on, rtol=1e-7, atol=1e-10)
    assert res_auto.engine_used == "trbdf2"
    assert float(res_auto.v("vout")[-1]) > 0.0


def test_continuous_snapshot_and_pickle_resume():
    for eng in ("exact", "trbdf2"):
        b_full, ch_full, obs_full = _pi_rc_chain()
        full = p.simulate(b_full, 1.0e-3, engine=eng, step_observer=obs_full,
                          rtol=1e-9, atol=1e-12)

        b_split, ch_split, obs_split = _pi_rc_chain()
        p1 = p.simulate(b_split, 0.5e-3, engine=eng, step_observer=obs_split,
                        rtol=1e-9, atol=1e-12)
        snap = pickle.loads(pickle.dumps(p1.final_snapshot))
        assert len(snap.continuous_control_state) > 0
        p2 = p.simulate(b_split, 1.0e-3, engine=eng, step_observer=obs_split,
                        resume_from=snap, rtol=1e-9, atol=1e-12)
        assert abs(float(p2.v("vout")[-1]) - float(full.v("vout")[-1])) < 1e-8


def test_continuous_feedback_loop_and_signal_demux():
    # Defect 1: continuous loop broken by Integrator compiles after _assign_groups
    def make_loop():
        b = p.CircuitBuilder()
        b.add_resistor("R", "u", "gnd", 1000.0)
        ch = p.MixedDomainBlockChain(rate=p.Rate.continuous())
        ch.add("g", p.Gain(1.0), inputs=dict(x=1.0), output="sp")
        ch.add("err", p.Subtract(), inputs=dict(a="channel:sp", b="channel:fb"), output="e")
        ch.add("intg", p.Integrator(gain=1000.0), inputs=dict(x="channel:e"), output="x")
        ch.add("fb", p.Gain(1.0), inputs=dict(x="channel:x"), output="fb")
        ch.drive_source(b, "x", ("v", "u", "gnd"))
        obs = ch.make_step_observer(b)
        return b, ch, obs

    oracle = 1.0 - math.exp(-1.0)
    b1, _, o1 = make_loop()
    re = p.simulate(b1, 1.0e-3, engine="exact", step_observer=o1, rtol=1e-9, atol=1e-12)
    b2, _, o2 = make_loop()
    rt = p.simulate(b2, 1.0e-3, engine="trbdf2", step_observer=o2, rtol=1e-8, atol=1e-12)
    b3, _, o3 = make_loop()
    rp = p.simulate(b3, 1.0e-3, dt=1.0e-6, engine="pwl", step_observer=o3)
    assert abs(float(re.v("u")[-1]) - oracle) < 1e-9
    assert abs(float(rt.v("u")[-1]) - oracle) < 1e-6
    assert abs(float(rp.v("u")[-1]) - oracle) < 1e-5

    # Defect 2: multi-output continuous SignalDemux replicates input to all ports
    def make_demux():
        b = p.CircuitBuilder()
        b.add_voltage_source("Vin", "vin", "gnd", 2.0)
        b.add_resistor("R_load", "vin", "gnd", 1000.0)
        b.add_resistor("R1", "u0", "gnd", 1000.0)
        b.add_resistor("R2", "u1", "gnd", 1000.0)
        ch = p.MixedDomainBlockChain(rate=p.Rate.continuous())
        ch.add("demux", p.SignalDemux(n_outputs=2),
               inputs=dict(x="vin"), output=("o0", "o1"))
        ch.drive_source(b, "o0", ("v", "u0", "gnd"))
        ch.drive_source(b, "o1", ("v", "u1", "gnd"))
        obs = ch.make_step_observer(b)
        return b, ch, obs

    for eng, kw in (("exact", {}), ("trbdf2", {}), ("pwl", {"dt": 1e-5})):
        bd, _, od = make_demux()
        rd = p.simulate(bd, 1e-4, engine=eng, step_observer=od, **kw)
        assert abs(float(rd.v("u0")[-1]) - 2.0) < 1e-9
        assert abs(float(rd.v("u1")[-1]) - 2.0) < 1e-9


def test_pwa_transition_persistence_and_pi_sliding_mode():
    # Defect 3a: LookupTable1D does not revert region at final knot or extrapolate
    def make_lut():
        b = p.CircuitBuilder()
        b.add_resistor("R", "u", "vout", 1000.0)
        b.add_capacitor("C", "vout", "gnd", 1e-6)
        ch = p.MixedDomainBlockChain(rate=p.Rate.continuous())
        ch.add("pi", p.PIController(Kp=0.0, Ki=2000.0, output_min=-100.0, output_max=100.0),
               inputs=dict(setpoint=2.0, measured="vout"), output="xi")
        ch.add("lut", p.LookupTable1D(xs=(0.0, 0.4, 0.9, 1.4, 2.0),
                                      ys=(0.0, 1.2, 0.6, 2.2, 1.0)),
               inputs=dict(x="channel:xi"), output="u_cmd")
        ch.drive_source(b, "u_cmd", ("v", "u", "gnd"))
        obs = ch.make_step_observer(b)
        return b, ch, obs

    be, _, oe = make_lut()
    re = p.simulate(be, 2.0e-3, engine="exact", step_observer=oe, rtol=1e-9, atol=1e-12)
    bt, _, ot = make_lut()
    rt = p.simulate(bt, 2.0e-3, engine="trbdf2", step_observer=ot, rtol=1e-8, atol=1e-12)
    assert abs(float(re.v("u")[-1]) - 1.0) < 1e-9
    assert abs(float(rt.v("u")[-1]) - 1.0) < 1e-9
    assert abs(float(re.v("vout")[-1]) - float(rt.v("vout")[-1])) < 1e-6

    # Defect 3b: PIController initial anti-windup unlocks cleanly when error reverses
    def make_aw():
        b = p.CircuitBuilder()
        b.add_resistor("R", "u", "vout", 1000.0)
        b.add_capacitor("C", "vout", "gnd", 1e-6)
        ch = p.MixedDomainBlockChain(rate=p.Rate.continuous())
        ch.add("pi", p.PIController(Kp=1.0, Ki=2000.0, output_min=-1.5, output_max=1.5,
                                    integrator_state=3.0),
               inputs=dict(setpoint=0.5, measured="vout"), output="u_cmd")
        ch.drive_source(b, "u_cmd", ("v", "u", "gnd"))
        obs = ch.make_step_observer(b)
        return b, ch, obs

    baw1, _, oaw1 = make_aw()
    raw_e = p.simulate(baw1, 2.5e-3, engine="exact", step_observer=oaw1, rtol=1e-9, atol=1e-12)
    baw2, _, oaw2 = make_aw()
    raw_t = p.simulate(baw2, 2.5e-3, engine="trbdf2", step_observer=oaw2, rtol=1e-8, atol=1e-12)
    baw3, _, oaw3 = make_aw()
    raw_p = p.simulate(baw3, 2.5e-3, dt=1e-6, engine="pwl", step_observer=oaw3)
    assert abs(float(raw_e.v("vout")[-1]) - float(raw_p.v("vout")[-1])) < 1e-3
    assert abs(float(raw_e.v("vout")[-1]) - float(raw_t.v("vout")[-1])) < 1e-6

    # Defect 3c: PIController sliding mode never violates output_max=1.2
    # Exact sliding trajectory exits at t1=1e-3*ln(18/5), v(2ms)=1.0086593528114853
    def make_slide():
        b = p.CircuitBuilder()
        b.add_resistor("R", "u", "vout", 1000.0)
        b.add_capacitor("C", "vout", "gnd", 1e-6)
        ch = p.MixedDomainBlockChain(rate=p.Rate.continuous())
        ch.add("pi", p.PIController(Kp=2.0, Ki=5000.0, output_min=-1.2, output_max=1.2),
               inputs=dict(setpoint=1.0, measured="vout"), output="u_cmd")
        ch.drive_source(b, "u_cmd", ("v", "u", "gnd"))
        obs = ch.make_step_observer(b)
        return b, ch, obs

    slide_oracle = 1.0086593528114853
    bs1, _, os1 = make_slide()
    rse = p.simulate(bs1, 2.0e-3, engine="exact", step_observer=os1, rtol=1e-9, atol=1e-12)
    bs2, _, os2 = make_slide()
    rst = p.simulate(bs2, 2.0e-3, engine="trbdf2", step_observer=os2, rtol=1e-8, atol=1e-12)
    assert float(np.max(np.asarray(rse.v("u"), dtype=float))) <= 1.2 + 1e-9
    assert float(np.max(np.asarray(rst.v("u"), dtype=float))) <= 1.2 + 1e-9
    assert abs(float(rse.v("vout")[-1]) - slide_oracle) < 1e-8
    assert abs(float(rst.v("vout")[-1]) - slide_oracle) < 1e-6


def test_bounded_integrator_time_input_and_mixed_rate():
    # Defect 4: Bounded Integrator driven by fast pulse crossing zero recovers in trbdf2
    def make_int():
        b = p.CircuitBuilder()
        b.add_pulse_voltage_source("Vp", "vp", "gnd", 1.0, -1.0,
                                   0.5e-3, 1.0e-3, 10e-3, 1e-6, 1e-6)
        b.add_resistor("R_in", "vp", "gnd", 1000.0)
        b.add_resistor("R_u", "u", "gnd", 1000.0)
        ch = p.MixedDomainBlockChain(rate=p.Rate.continuous())
        ch.add("intg", p.Integrator(gain=4000.0, output_min=-1.0, output_max=1.0),
               inputs=dict(x="vp"), output="u_cmd")
        ch.drive_source(b, "u_cmd", ("v", "u", "gnd"))
        obs = ch.make_step_observer(b)
        return b, ch, obs

    bi1, _, oi1 = make_int()
    rie = p.simulate(bi1, 2.0e-3, engine="exact", step_observer=oi1, rtol=1e-9, atol=1e-12)
    bi2, _, oi2 = make_int()
    rit = p.simulate(bi2, 2.0e-3, engine="trbdf2", step_observer=oi2, rtol=1e-8, atol=1e-12)
    bi3, _, oi3 = make_int()
    rip = p.simulate(bi3, 2.0e-3, dt=1e-6, engine="pwl", step_observer=oi3)
    assert abs(float(rie.v("u")[-1]) - float(rit.v("u")[-1])) < 1e-6
    assert abs(float(rie.v("u")[-1]) - float(rip.v("u")[-1])) < 1e-2

    # Defect 5: Continuous time input (x="time") in exact propagator
    def make_time():
        b = p.CircuitBuilder()
        b.add_resistor("R", "u", "vout", 1000.0)
        b.add_capacitor("C", "vout", "gnd", 1e-6)
        ch = p.MixedDomainBlockChain(rate=p.Rate.continuous())
        ch.add("ramp", p.Gain(1000.0), inputs=dict(x="time"), output="u_cmd")
        ch.drive_source(b, "u_cmd", ("v", "u", "gnd"))
        obs = ch.make_step_observer(b)
        return b, ch, obs

    time_oracle = math.exp(-1.0)
    bt1, _, ot1 = make_time()
    rte = p.simulate(bt1, 1.0e-3, engine="exact", step_observer=ot1, rtol=1e-9, atol=1e-12)
    bt2, _, ot2 = make_time()
    rtt = p.simulate(bt2, 1.0e-3, engine="trbdf2", step_observer=ot2, rtol=1e-8, atol=1e-12)
    bt3, _, ot3 = make_time()
    rtp = p.simulate(bt3, 1.0e-3, dt=1e-6, engine="pwl", step_observer=ot3)
    assert abs(float(rte.v("vout")[-1]) - time_oracle) < 1e-9
    assert abs(float(rtt.v("vout")[-1]) - time_oracle) < 1e-6
    assert abs(float(rtp.v("vout")[-1]) - time_oracle) < 1e-6

    # Defect 6: Mixed-rate Discrete(Gain) -> Continuous(PI) -> RC executes t=0 tick
    def make_mixed():
        b = p.CircuitBuilder()
        b.add_resistor("R", "u", "vout", 1000.0)
        b.add_capacitor("C", "vout", "gnd", 1e-6)
        ch = p.MixedDomainBlockChain()
        r_disc = p.Rate(1e-4)
        r_cont = p.Rate.continuous()
        ch.add("sp_disc", p.Gain(1.0), inputs=dict(x=1.0), output="sp", rate=r_disc)
        ch.add("pi", p.PIController(Kp=1.0, Ki=2000.0, output_min=-100.0, output_max=100.0),
               inputs=dict(setpoint="channel:sp", measured="vout"),
               output="u_cmd", rate=r_cont)
        ch.drive_source(b, "u_cmd", ("v", "u", "gnd"))
        obs = ch.make_step_observer(b)
        return b, ch, obs

    oracle_v1 = 1.0 - math.exp(-1.0) * math.cos(1.0)
    bm1, _, om1 = make_mixed()
    rme = p.simulate(bm1, 1.0e-3, engine="exact", step_observer=om1, rtol=1e-9, atol=1e-12)
    bm2, _, om2 = make_mixed()
    rmt = p.simulate(bm2, 1.0e-3, engine="trbdf2", step_observer=om2, rtol=1e-8, atol=1e-12)
    bm3, _, om3 = make_mixed()
    rmp = p.simulate(bm3, 1.0e-3, dt=1e-6, engine="pwl", step_observer=om3)
    assert abs(float(rme.v("vout")[-1]) - oracle_v1) < 1e-9
    assert abs(float(rmt.v("vout")[-1]) - oracle_v1) < 1e-6
    assert abs(float(rmp.v("vout")[-1]) - oracle_v1) < 1e-5


def test_continuous_to_discrete_mixed_rate():
    # Defect 8a: Continuous PI -> Discrete Comparator(100 us) -> gate(S1)
    # u_c(0) = 1.0 < 1.05, u_c(100 us) = 1.09033 > 1.05 -> S1 turns ON at t=100 us
    def make_c2d_gate():
        b = p.CircuitBuilder()
        b.add_resistor("R", "u", "vout", 1000.0)
        b.add_capacitor("C", "vout", "gnd", 1e-6)
        b.add_voltage_source("Vs", "vs", "gnd", 5.0)
        b.add_switch("S1", "vs", "sw_out", 1e8, 1e-12)
        b.add_resistor("R_sw", "sw_out", "gnd", 100.0)
        ch = p.MixedDomainBlockChain()
        r_cont = p.Rate.continuous()
        r_disc = p.Rate(100e-6)
        ch.add("pi", p.PIController(Kp=1.0, Ki=2000.0, output_min=-100.0, output_max=100.0),
               inputs=dict(setpoint=1.0, measured="vout"), output="u_c", rate=r_cont)
        ch.add("cmp", p.Comparator(threshold=1.05, hysteresis=0.0,
                                   output_high=1.0, output_low=0.0, state=False),
               inputs=dict(input_value="channel:u_c"), output="gate", rate=r_disc)
        ch.drive_source(b, "u_c", ("v", "u", "gnd"))
        obs = ch.make_step_observer(b)
        gate = ch.gate(b, {"gate": "S1"})
        return b, ch, obs, gate

    for eng, kw in (
        ("exact", {"rtol": 1e-9, "atol": 1e-12}),
        ("trbdf2", {"rtol": 1e-8, "atol": 1e-12}),
        ("pwl", {"dt": 1e-6}),
    ):
        b1, _, o1, g1 = make_c2d_gate()
        res = p.simulate(b1, 250e-6, engine=eng, step_observer=o1, switch_fn=g1, **kw)
        t = np.asarray(res.times, dtype=float)
        sw = np.asarray(res.switch_states, dtype=bool)[:, 0]
        on_idx = np.where(sw)[0]
        assert len(on_idx) > 0
        assert abs(float(t[on_idx[0]]) - 100e-6) < 2e-6

    # Defect 8b: Continuous PI -> Discrete Gain(100 us) -> drive_source (allow_implicit_segments=True)
    def make_c2d_drive():
        b = p.CircuitBuilder()
        b.add_resistor("R", "u", "vout", 1000.0)
        b.add_capacitor("C", "vout", "gnd", 1e-6)
        b.add_resistor("Rd", "vd", "vd_out", 1000.0)
        b.add_capacitor("Cd", "vd_out", "gnd", 1e-6)
        ch = p.MixedDomainBlockChain()
        r_cont = p.Rate.continuous()
        r_disc = p.Rate(100e-6)
        ch.add("pi", p.PIController(Kp=1.0, Ki=2000.0, output_min=-100.0, output_max=100.0),
               inputs=dict(setpoint=1.0, measured="vout"), output="u_c", rate=r_cont)
        ch.add("sample_g", p.Gain(1.0), inputs=dict(x="channel:u_c"),
               output="u_d", rate=r_disc)
        ch.drive_source(b, "u_c", ("v", "u", "gnd"))
        ch.drive_source(b, "u_d", ("v", "vd", "gnd"))
        obs = ch.make_step_observer(b)
        return b, ch, obs

    bd_e, _, od_e = make_c2d_drive()
    rd_e = p.simulate(bd_e, 450e-6, engine="exact", step_observer=od_e,
                      allow_implicit_segments=True, rtol=1e-9, atol=1e-12)
    bd_t, _, od_t = make_c2d_drive()
    rd_t = p.simulate(bd_t, 450e-6, engine="trbdf2", step_observer=od_t,
                      rtol=1e-8, atol=1e-12)
    bd_p, _, od_p = make_c2d_drive()
    rd_p = p.simulate(bd_p, 450e-6, dt=1e-6, engine="pwl", step_observer=od_p)
    assert abs(float(rd_e.v("vd_out")[-1]) - float(rd_t.v("vd_out")[-1])) < 1e-6
    assert abs(float(rd_e.v("vd_out")[-1]) - float(rd_p.v("vd_out")[-1])) < 1e-4


def test_mixed_continuous_discrete_resume_from_and_pickle():
    # Defect 9: _off_tick_grid skipped Continuous groups inconsistently with
    # enumerate(next_due_per_group(), start=1), raising ZeroDivisionError and
    # shifting indices for discrete groups declared after Continuous.
    def make_c_then_d():
        b = p.CircuitBuilder()
        b.add_resistor("R", "u", "vout", 1000.0)
        b.add_capacitor("C", "vout", "gnd", 1e-6)
        b.add_resistor("Rd", "vd", "vd_out", 1000.0)
        b.add_capacitor("Cd", "vd_out", "gnd", 1e-6)
        ch = p.MixedDomainBlockChain()
        r_cont = p.Rate.continuous()
        r_disc = p.Rate(100e-6)
        ch.add("pi", p.PIController(Kp=1.0, Ki=2000.0, output_min=-100.0, output_max=100.0),
               inputs=dict(setpoint=1.0, measured="vout"), output="u_c", rate=r_cont)
        ch.add("sample_g", p.Gain(1.0), inputs=dict(x="channel:u_c"),
               output="u_d", rate=r_disc)
        ch.drive_source(b, "u_c", ("v", "u", "gnd"))
        ch.drive_source(b, "u_d", ("v", "vd", "gnd"))
        obs = ch.make_step_observer(b)
        return b, ch, obs

    def make_d1_c_d2():
        b = p.CircuitBuilder()
        b.add_resistor("R", "u", "vout", 1000.0)
        b.add_capacitor("C", "vout", "gnd", 1e-6)
        b.add_resistor("Rd", "vd", "vd_out", 1000.0)
        b.add_capacitor("Cd", "vd_out", "gnd", 1e-6)
        ch = p.MixedDomainBlockChain()
        r_d1 = p.Rate(50e-6)
        r_cont = p.Rate.continuous()
        r_d2 = p.Rate(100e-6)
        ch.add("sp_g", p.Gain(1.0), inputs=dict(x=1.0), output="sp", rate=r_d1)
        ch.add("pi", p.PIController(Kp=1.0, Ki=2000.0, output_min=-100.0, output_max=100.0),
               inputs=dict(setpoint="channel:sp", measured="vout"),
               output="u_c", rate=r_cont)
        ch.add("sample_g", p.Gain(1.0), inputs=dict(x="channel:u_c"),
               output="u_d", rate=r_d2)
        ch.drive_source(b, "u_c", ("v", "u", "gnd"))
        ch.drive_source(b, "u_d", ("v", "vd", "gnd"))
        obs = ch.make_step_observer(b)
        return b, ch, obs

    for make_fn in (make_c_then_d, make_d1_c_d2):
        for eng, kw in (
            ("exact", {"allow_implicit_segments": True, "rtol": 1e-9, "atol": 1e-12}),
            ("trbdf2", {"rtol": 1e-8, "atol": 1e-12}),
            ("auto", {"rtol": 1e-8, "atol": 1e-12}),
            ("pwl", {"dt": 1e-6}),
        ):
            bf, _, of = make_fn()
            full = p.simulate(bf, 450e-6, engine=eng, step_observer=of, **kw)

            bs, _, os_ = make_fn()
            part1 = p.simulate(bs, 250e-6, engine=eng, step_observer=os_, **kw)
            snap = part1.final_snapshot
            part2 = p.simulate(bs, 450e-6, engine=eng, step_observer=os_,
                               resume_from=snap, **kw)
            assert abs(float(part2.v("vout")[-1]) - float(full.v("vout")[-1])) < 1e-6
            assert abs(float(part2.v("vd_out")[-1]) - float(full.v("vd_out")[-1])) < 1e-6

            snap_pk = pickle.loads(pickle.dumps(snap))
            bs_pk, _, os_pk = make_fn()
            part2_pk = p.simulate(bs_pk, 450e-6, engine=eng, step_observer=os_pk,
                                  resume_from=snap_pk, **kw)
            assert abs(float(part2_pk.v("vout")[-1]) - float(full.v("vout")[-1])) < 1e-6
            assert abs(float(part2_pk.v("vd_out")[-1]) - float(full.v("vd_out")[-1])) < 1e-6





def test_controller_period_with_a_continuous_chain_is_refused():
    """A period would tick the chain and never bind its continuous part: v(vout) stayed at
    0.000 V at 1 ms (closed form 0.801233889654) with no message. It is refused by name."""
    b, _, obs = _pi_rc_chain()
    with pytest.raises(p.OptionsError, match="controller_period") as ei:
        p.simulate(b, 1e-3, dt=1e-6, step_observer=obs, controller_period=1e-5)
    assert ei.value.option == "controller_period"
    b, _, obs = _pi_rc_chain()
    res = p.simulate(b, 1e-3, dt=1e-6, step_observer=obs)
    assert float(np.asarray(res.v("vout"))[-1]) == pytest.approx(0.801233889654, rel=1e-3)


def test_a_wrapped_or_missing_continuous_observer_is_refused():
    """A chain whose observer reaches simulate() wrapped (a lambda, a Monitor) or whose gate is
    passed alone was never bound to the kernel: v(vout) read -0.0 V at 1 ms on pwl, trbdf2,
    exact and auto (closed form 0.8012 V), and the hysteresis RL's i(L) stayed at 1e-11 A
    (it should reach 5.5 A). Each is now refused, and a wrapped gate beside the unwrapped
    observer still runs."""
    from pulsim.control import Monitor
    for eng, kw in (("pwl", dict(dt=1e-6)), ("trbdf2", dict(controller_period=1e-5)),
                    ("exact", dict(controller_period=1e-5))):
        b, _, obs = _pi_rc_chain()
        with pytest.raises(p.ControlGraphBuildError, match="never bound"):
            p.simulate(b, 1e-3, engine=eng, step_observer=lambda t, x: obs(t, x), **kw)
    b, _, obs = _pi_rc_chain()
    with pytest.raises(p.ControlGraphBuildError, match="never bound"):
        p.simulate(b, 1e-3, engine="trbdf2", step_observer=Monitor(obs, 1e-5))
    for eng in ("trbdf2", "exact"):
        b, _, _, gate = _rl_hysteresis()
        with pytest.raises(p.ControlGraphBuildError, match="never bound"):
            p.simulate(b, 1e-3, engine=eng, switch_fn=gate, rtol=1e-8)
    b, _, obs, gate = _rl_hysteresis()
    res = p.simulate(b, 1e-3, engine="trbdf2", step_observer=obs,
                     switch_fn=lambda t: gate(t), rtol=1e-8)
    assert float(np.max(np.asarray(res.i("L")))) == pytest.approx(5.5, rel=1e-6)


@pytest.mark.parametrize("eps", [3e-8, 1e-7])
def test_trbdf2_diode_turn_off_inside_a_comparator_landing_step(eps):
    """A freewheel diode turns off at t_d (closed form) inside the trbdf2 step that also holds a
    comparator crossing at t_d + eps. The landing used to be committed before the diode check:
    the diode stayed ON with i(L) = -5e4*eps A (-5e-4 A at eps = 1e-7) and node sw spiked to
    1.9e8 V; the exact engine reads 0. The diode now turns off first, the comparator still lands
    at t_d + eps, and the peak current keeps its closed form."""
    L, R, Vb, Vin, t1 = 1e-3, 1.0, 5.0, 10.0, 0.5e-3
    i0 = (Vin - Vb) / R * (1.0 - math.exp(-R * t1 / L))
    td = t1 + L / R * math.log((i0 + Vb / R) / (Vb / R))
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "in", "gnd", Vin)
    b.add_switch("S1", "in", "sw", 1e8, 1e-12)
    b.add_diode("D1", "gnd", "sw", 1e8, 1e-12)
    b.add_inductor("L", "sw", "n1", L)
    b.add_resistor("R", "n1", "out", R)
    b.add_voltage_source("Vb", "out", "gnd", Vb)
    b.add_resistor("Rd", "dmy", "gnd", 1.0)
    ch = p.MixedDomainBlockChain(rate=p.Continuous)
    ch.add("c1", p.Comparator(threshold=t1, hysteresis=1e-12, output_high=0.0,
                              output_low=1.0, state=False),
           inputs=dict(input_value="time"), output="gate")
    ch.add("c2", p.Comparator(threshold=td + eps, hysteresis=1e-12, output_high=1.0,
                              output_low=0.0, state=False),
           inputs=dict(input_value="time"), output="mark")
    ch.drive_source(b, "mark", ("v", "dmy", "gnd"))
    obs = ch.make_step_observer(b)
    gate = ch.gate(b, {"gate": "S1"})
    res = p.simulate(b, 1.2e-3, engine="trbdf2", step_observer=obs, switch_fn=gate,
                     rtol=1e-8, atol=1e-11)
    t = np.asarray(res.times)
    i_l = np.asarray(res.i("L"))
    assert float(i_l.min()) > -1e-9            # g_off leakage is ~2e-12 A
    assert float(np.min(np.abs(t - (td + eps)))) < 1e-12
    assert float(i_l.max()) == pytest.approx(i0, rel=1e-6)


def test_pwl_bounded_integrator_holds_its_state_at_the_bound():
    """A bounded integrator (gain 1e4, input +1 V) crossing its bound in the second half of a
    pwl step has no Newton root; its state is held AT the bound (closed form). The old 2-cycle
    exemption kept an iterate and the next step overshot to 1.01: after the input reverses at
    150 us, u(170 us) read 0.8150 for both bounds below (the windup shows), and now reads
    bound - 0.2 plus the same edge offset for both."""
    def run(hi):
        b = p.CircuitBuilder()
        b.add_pulse_voltage_source("Vp", "vp", "gnd", 1.0, -1.0, 150e-6, 1.0, 2.0, 1e-9, 1e-9)
        b.add_resistor("R_in", "vp", "gnd", 1e3)
        b.add_resistor("R_u", "u", "gnd", 1e3)
        ch = p.MixedDomainBlockChain(rate=p.Rate.continuous())
        ch.add("intg", p.Integrator(gain=1e4, output_min=-10.0, output_max=hi),
               inputs=dict(x="vp"), output="u_cmd")
        ch.drive_source(b, "u_cmd", ("v", "u", "gnd"))
        res = p.simulate(b, 2e-4, dt=1e-6, engine="pwl", step_observer=ch.make_step_observer(b))
        t = np.asarray(res.times)
        return float(np.asarray(res.v("u"))[np.searchsorted(t, 170e-6 - 1e-12)]) - (hi - 0.2)
    off_a, off_b = run(1.0072), run(1.0077)   # crossings at 100.72 and 100.77 us
    assert off_a == pytest.approx(off_b, rel=1e-6)


def test_a_zero_band_continuous_comparator_that_reads_the_circuit_is_refused():
    """The hysteresis RL with hysteresis=0 fired at every step: the exact engine filled 3 GB in
    50 s. It is refused when the chain is built; a zero band driven by time still runs."""
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "in", "gnd", 10.0)
    b.add_switch("S1", "in", "sw", 1e8, 1e-12)
    b.add_diode("D1", "gnd", "sw", 1e8, 1e-12)
    b.add_resistor("R", "sw", "n1", 1.0)
    b.add_inductor("L", "n1", "gnd", 1e-3)
    ch = p.MixedDomainBlockChain(rate=p.Continuous)
    ch.add("cmp", p.Comparator(threshold=5.0, hysteresis=0.0, output_high=0.0,
                               output_low=1.0, state=False),
           inputs=dict(input_value="current:L"), output="gate")
    with pytest.raises(p.ControlGraphBuildError, match="hysteresis > 0"):
        ch.make_step_observer(b)
    b2 = p.CircuitBuilder()
    b2.add_resistor("Rd", "dmy", "gnd", 1.0)
    ch2 = p.MixedDomainBlockChain(rate=p.Continuous)
    ch2.add("c", p.Comparator(threshold=1e-4, hysteresis=0.0, output_high=1.0,
                              output_low=0.0, state=False),
            inputs=dict(input_value="time"), output="mark")
    ch2.drive_source(b2, "mark", ("v", "dmy", "gnd"))
    res = p.simulate(b2, 2e-4, engine="trbdf2", step_observer=ch2.make_step_observer(b2))
    assert float(np.asarray(res.v("dmy"))[-1]) == pytest.approx(1.0, rel=1e-9)


def test_pwl_saturating_pi_holds_at_its_bound():
    """A continuous PI (Kp = 0.5) that saturates from below cycles its inner Newton between
    the held and the integrating root; once the 2-cycle exemption was removed this aborted
    the pwl run at 0.69 ms. Its held state is the one where Kp*err + x_i is the bound."""
    def run(eng, **kw):
        b = p.CircuitBuilder()
        b.add_resistor("R", "u", "vout", 1000.0)
        b.add_capacitor("C", "vout", "gnd", 1e-6)
        ch = p.MixedDomainBlockChain()
        ch.add("pi", p.PIController(Kp=0.5, Ki=2000.0, output_min=-2.0, output_max=2.0),
               inputs=dict(setpoint=5.0, measured="vout"), output="u_c",
               rate=p.Rate.continuous())
        ch.drive_source(b, "u_c", ("v", "u", "gnd"))
        return p.simulate(b, 5e-3, engine=eng, step_observer=ch.make_step_observer(b), **kw)

    r = run("pwl", dt=1e-6)
    ref = run("trbdf2", rtol=1e-8, atol=1e-12)
    assert float(r.v("u")[-1]) == pytest.approx(2.0, rel=1e-9)
    # closed form 2 (1 - exp(-t/RC)) after saturation; both engines agree to 3e-8
    assert float(r.v("vout")[-1]) == pytest.approx(float(ref.v("vout")[-1]), rel=1e-6)


def _freewheel_cell(case: str, pwm: bool = False):
    """An RL load fed by S1, freewheeling through diodes when S1 opens; S1 is driven by a
    hysteretic comparator on i(L) (or, with `pwm`, by a 10 kHz time gate while the same
    comparator chain is attached as the step observer)."""
    b = p.CircuitBuilder()
    b.add_voltage_source("Vin", "in", "gnd", 10.0)
    b.add_switch("S1", "in", "sw", 1e8, 1e-12)
    if case == "par2":    # two parallel freewheel diodes, V_f 0.7 / 1.5 V: only D1 conducts
        b.add_diode("D1", "gnd", "sw", 1e3, 1e-12, V_f=0.7)
        b.add_diode("D2", "gnd", "sw", 1e3, 1e-12, V_f=1.5)
        th, hy, L, R = 5.0, 1.0, 1e-3, 1.0
    elif case == "ser":   # a series pair D1-D2 with a lower-threshold clamp D3 across D2
        b.add_diode("D1", "mid", "sw", 1e3, 1e-12, V_f=0.7)
        b.add_diode("D2", "gnd", "mid", 1e3, 1e-12, V_f=0.7)
        b.add_diode("D3", "gnd", "mid", 1e3, 1e-12, V_f=0.3)
        th, hy, L, R = 5.0, 1.0, 1e-3, 1.0
    else:                 # "ideal2": two parallel ideal branch diodes (a loop when both ON)
        b.add_diode("D1", "gnd", "sw", None, 1e-12, form="branch", R_on=0.0)
        b.add_diode("D2", "gnd", "sw", None, 1e-12, form="branch", R_on=0.0)
        th, hy, L, R = 3.0, 0.8, 5e-4, 2.0
    b.add_resistor("R", "sw", "n1", R)
    b.add_inductor("L", "n1", "gnd", L)
    ch = p.MixedDomainBlockChain(rate=p.Continuous)
    ch.add("cmp", p.Comparator(threshold=th, hysteresis=hy, output_high=0.0, output_low=1.0,
                               state=False),
           inputs=dict(input_value="current:L"), output="gate")
    obs = ch.make_step_observer(b)
    if pwm:
        k = int(b.switch_index_of("S1"))

        def gate(t):
            m = p.SwitchStateMask(3)   # S1, D1, D2
            m.set(k, (t % 1e-4) < 5e-5)
            return m
    else:
        gate = ch.gate(b, {"gate": "S1"})
    return b, obs, gate


def _masks_after_s1_edges(b, r):
    idx = []
    for n in ("S1", "D1", "D2", "D3"):
        try:
            idx.append(int(b.switch_index_of(n)))
        except Exception:
            pass
    ss = np.asarray([[row[k] for k in idx] for row in r.switch_states], bool)
    e = np.where(ss[1:, 0] != ss[:-1, 0])[0] + 1
    # the event row and the row after it: the mask each engine decided at the edge
    return [("".join("1" if v else "0" for v in ss[j]),
             "".join("1" if v else "0" for v in ss[min(j + 1, len(ss) - 1)])) for j in e]


@pytest.mark.parametrize("case", ["par2", "ser", "ideal2"])
def test_trbdf2_comparator_event_settle_reads_dsed_masks(case):
    """At a comparator event that opens S1 onto the freewheel diodes, trbdf2 decides the same
    mask as the exact engine at every edge. Before: the settle re-solved the pre-event mask on
    every round (par2 recorded both diodes ON, i(D2) = -397 A, v(sw) = -1.10 V for dsed's
    -0.7055 V; ser: -197 A), and probing each round's bits without pwl's round-off floor turned
    a released ideal diode (ideal2, v = 0 exactly) back ON into its loop: a refusal."""
    t_end = 2.5e-3 if case != "ideal2" else 1.5e-3
    b, obs, gate = _freewheel_cell(case)
    ref = p.simulate(b, t_end, engine="exact", step_observer=obs, switch_fn=gate,
                     rtol=1e-9, atol=1e-12)
    b, obs, gate = _freewheel_cell(case)
    r = p.simulate(b, t_end, engine="trbdf2", step_observer=obs, switch_fn=gate,
                   rtol=1e-8, atol=1e-11)
    m_ref, m_tr = _masks_after_s1_edges(b, ref), _masks_after_s1_edges(b, r)
    assert len(m_ref) >= 6
    n = min(len(m_ref), len(m_tr))
    assert abs(len(m_ref) - len(m_tr)) <= 1   # the last edge may fall either side of t_end
    assert m_tr[:n] == m_ref[:n]
    if case != "ser":
        # a real miss reads hundreds of amperes; D2's OFF leak is ~1e-12 A
        assert float(np.max(np.abs(r.i("D2")))) < 1e-6


def test_trbdf2_time_edge_with_a_continuous_observer_keeps_a_released_ideal_diode_off():
    """A 10 kHz time gate opens S1 onto two parallel ideal freewheel diodes while a continuous
    comparator chain is attached (the engine's nonlinear-refresh path, which has no noise bound).
    The edge's cascade releases D2 from the loop; its voltage then reads 0 = V_th exactly and the
    raw law turned it back ON: the run was refused (ideal_voltage_loop). pwl's round-off floor
    keeps it OFF, as the exact engine and the observer-free run decide."""
    b, obs, gate = _freewheel_cell("ideal2", pwm=True)
    ref = p.simulate(b, 1e-3, engine="exact", step_observer=obs, switch_fn=gate,
                     rtol=1e-9, atol=1e-12)
    b, obs, gate = _freewheel_cell("ideal2", pwm=True)
    r = p.simulate(b, 1e-3, engine="trbdf2", step_observer=obs, switch_fn=gate,
                   rtol=1e-8, atol=1e-11)
    m_ref, m_tr = _masks_after_s1_edges(b, ref), _masks_after_s1_edges(b, r)
    assert len(m_ref) >= 18 and abs(len(m_ref) - len(m_tr)) <= 1
    n = min(len(m_ref), len(m_tr))
    assert m_tr[:n] == m_ref[:n]
    assert float(np.max(np.abs(r.i("D2")))) < 1e-6
    assert float(r.i("L")[-1]) == pytest.approx(float(ref.i("L")[-1]), rel=1e-6)
