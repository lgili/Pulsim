#!/usr/bin/env python3
"""IM indirect FOC, closed loop, with a torque-step response.

Sensored indirect field-oriented control (IFOC) of the 4 kW squirrel-cage
IM. The controller is a ``MixedDomainBlockChain`` of kernel blocks:

  i_a, i_b, i_c (from the R_s drops) ── Clarke ── Park(θ_e) ── i_d, i_q
  i_d_ref, i_q_ref ──→ PI(i_d), PI(i_q) + dq decoupling ──→ v_d, v_q
  v_d, v_q ── Inverse Park(θ_e) ── Inverse Clarke ──→ v_a, v_b, v_c

  θ_e = pp·θ_m (encoder)  +  ∫ ω_sl dt,   ω_sl = i_q_ref / (T_r · i_d_ref)

The only Python block is the encoder: it reads the rotor angle and speed
that the IM observer (``make_induction_motor_observer``) integrates.

Sequence
--------
* 0 – 400 ms: magnetise. i_d_ref = 8 A, i_q_ref = 0, so ω_sl = 0 and the
  rotor flux builds along the commanded d axis with T_r = 77 ms
  (|ψ_r| → L_m·i_d_ref = 0.699 Wb; 5.2 T_r leave 0.6 % to go).
* 400 ms: torque step to RATED torque, i_q_ref 0 → 13.163 A, the i_q
  that gives the nameplate model's T_rated = P/ω_sync = 25.465 Nm at this
  flux: T_em = 1.5·pp·(L_m²/L_r)·i_d_ref·i_q_ref. (|i_dq| = 15.4 A peak,
  1.36× the model's rated 11.3 A peak: at i_d_ref = 8 A the flux is below
  rated, so rated torque takes more q current.) The bus has the headroom:
  peak |v_dq| = 252.1 V against the 326.6 V limit over the run.
  The PI zero cancels the plant pole R_s / (σL_s), so with exact dq
  decoupling the current loop is first order at ω_cl = 2π·100 rad/s:
  a 10–90 % rise of ln(9)/ω_cl = 3.50 ms. Measured: 3.05 ms. The
  decoupling feeds forward the COMMANDED slip ω_sl at once, while the
  real flux slip builds with i_q: an extra q-axis kick of
  ω_sl·L_s·i_d = 16.2 V at the step. (At the earlier 6 A step: without
  ω_sl in the feed-forward the rise was 4.60 ms; with the slip of the
  MEASURED i_q, 3.25 ms.) T_em reaches 90 % 3.30 ms after the step (one
  electrical cycle there is 295 ms) and |ψ_r| stays within 1.81 % of
  L_m·i_d_ref after it (0.66 % for the 6 A step).

Topology simplification: the controller's phase voltages drive three
ideal sources (no inverter, no PWM), which isolates the control law.

Measured here at dt = 50 µs (last 100 ms, ω_m = 125.2 rad/s, still
accelerating): i_d = 8.001 A, i_q = 13.164 A, T_em = 25.559 Nm (+0.37 %
on 25.465 Nm: the observer's EMF reaches the circuit one step late; the
6 A step of the previous version read 11.659 Nm, +0.45 % on 11.607).
``test_examples_claims.py`` pins these and the rise.
"""

from __future__ import annotations

import math

import numpy as np

import pulsim as p

P_RATED, V_LL, F_NOM, PP = 4_000.0, 400.0, 50.0, 2
I_D_REF = 8.0        # A — magnetising
T_STEP = 0.400       # s — torque step instant
V_LIMIT = math.sqrt(2.0) * V_LL / math.sqrt(3.0)   # phase peak ≈ 326 V
OMEGA_CL = 2.0 * math.pi * 100.0                    # current-loop bandwidth
DT = 50e-6
T_END = 1.0


def main():
    b = p.CircuitBuilder()
    src_ids = []
    for ph in "abc":
        src_ids.append(b.graph.num_branches)
        b.add_voltage_source(f"V{ph}", ph, "gnd", 0.0)
    kw = p.im_parameters_from_nameplate(
        P_rated_W=P_RATED, V_LL_V=V_LL, f_Hz=F_NOM, pole_pairs=PP)
    diag = kw.pop("_diagnostics")
    # B = 0.1 N·m·s/rad: the speed settles at T_em / B instead of running away.
    motor = p.add_induction_motor(
        b, name="IM", phase_nodes=("a", "b", "c"), neutral_node="n",
        T_load=0.0, B=0.10, **kw)
    b.add_resistor("R_leak", "n", "gnd", 1e6)
    im_obs, im_b_extra = p.make_induction_motor_observer(b, motor, dt=DT)
    src_idx = [b.pool.branch_var_id_for_source(s, b.graph) for s in src_ids]

    L_s, L_r, L_m, R_s = kw["L_s"], kw["L_r"], kw["L_m"], kw["R_s"]
    # rated torque (the nameplate model's P/ω_sync) at this flux
    I_Q_REF = diag["T_rated_Nm"] / (1.5 * PP * (L_m * L_m / L_r) * I_D_REF)
    Tr = L_r / kw["R_r"]
    L_sigma_s = (1.0 - L_m * L_m / (L_s * L_r)) * L_s
    KP_I = L_sigma_s * OMEGA_CL           # PI zero on the plant pole
    KI_I = KP_I * R_s / L_sigma_s

    def encoder(t):                       # sensored: the rotor's own state
        return PP * motor.mech.theta_rad, PP * motor.mech.omega_rad_s

    ch = p.MixedDomainBlockChain()
    for ph in "abc":                      # i = (v_phase - v_mid) / R_s
        ch.add(f"vrs_{ph}", p.Subtract(), inputs=dict(a=ph, b=f"IM_R_mid_{ph}"),
               output=f"vrs_{ph}")
        ch.add(f"i_{ph}", p.Gain(k=1.0 / R_s), inputs=dict(x=f"channel:vrs_{ph}"),
               output=f"i_{ph}")
    ch.add("encoder", p.PythonBlock(encoder), inputs=dict(t="time"),
           output=("theta_r", "omega_r"))
    ch.add("iq_ref", p.Comparator(threshold=T_STEP, output_high=I_Q_REF),
           inputs=dict(input_value="time"), output="iq_ref")
    ch.add("w_sl", p.Gain(k=1.0 / (Tr * I_D_REF)), inputs=dict(x="channel:iq_ref"),
           output="w_sl")
    ch.add("th_sl", p.Integrator(), inputs=dict(x="channel:w_sl", dt="dt"),
           output="th_sl")
    ch.add("theta_e", p.Sum(), inputs=dict(inputs=("channel:theta_r", "channel:th_sl")),
           output="theta_e")
    ch.add("omega_e", p.Sum(), inputs=dict(inputs=("channel:omega_r", "channel:w_sl")),
           output="omega_e")
    ch.add("clarke", p.ClarkeTransform(),
           inputs=dict(a="channel:i_a", b="channel:i_b", c="channel:i_c"),
           output=("i_al", "i_be", "i_0"))
    ch.add("park", p.ParkTransform(),
           inputs=dict(alpha="channel:i_al", beta="channel:i_be", theta="channel:theta_e"),
           output=("i_d", "i_q"))
    for ax, ref in (("d", I_D_REF), ("q", "channel:iq_ref")):
        ch.add(f"pi_{ax}", p.PIController(Kp=KP_I, Ki=KI_I, output_min=-V_LIMIT,
                                          output_max=V_LIMIT),
               inputs=dict(setpoint=ref, measured=f"channel:i_{ax}", dt="dt"),
               output=f"u_{ax}")
    # dq decoupling: v_d -= ω_e·σL_s·i_q, v_q += ω_e·L_s·i_d
    ch.add("wiq", p.MathBlock(op="mul"), inputs=dict(a="channel:omega_e", b="channel:i_q"),
           output="wiq")
    ch.add("wid", p.MathBlock(op="mul"), inputs=dict(a="channel:omega_e", b="channel:i_d"),
           output="wid")
    ch.add("vd_ff", p.Sum(weights=(1.0, -L_sigma_s)),
           inputs=dict(inputs=("channel:u_d", "channel:wiq")), output="vd_ff")
    ch.add("vq_ff", p.Sum(weights=(1.0, L_s)),
           inputs=dict(inputs=("channel:u_q", "channel:wid")), output="vq_ff")
    for ax in "dq":
        ch.add(f"v_{ax}", p.Limiter(output_min=-V_LIMIT, output_max=V_LIMIT),
               inputs=dict(x=f"channel:v{ax}_ff"), output=f"v_{ax}")
    ch.add("ipark", p.InverseParkTransform(),
           inputs=dict(d="channel:v_d", q="channel:v_q", theta="channel:theta_e"),
           output=("v_al", "v_be"))
    ch.add("iclarke", p.InverseClarkeTransform(),
           inputs=dict(alpha="channel:v_al", beta="channel:v_be"),
           output=("v_a", "v_b", "v_c"))
    chain_obs = ch.make_step_observer(b, dt=DT)

    log = {k: [] for k in ("t", "i_d", "i_q", "omega", "T_em", "psi", "vd", "vq")}

    def step_observer(t, x):
        im_obs(t, x)                      # rotor flux, EMF, mechanics
        chain_obs(t, x)                   # the controller, on the same step
        log["t"].append(t)
        log["i_d"].append(ch.get("i_d"))
        log["i_q"].append(ch.get("i_q"))
        log["omega"].append(motor.mech.omega_rad_s)
        log["T_em"].append(motor.last_T_em_Nm)
        log["psi"].append(math.hypot(motor.psi_r_alpha_Wb, motor.psi_r_beta_Wb))
        log["vd"].append(ch.get("vd_ff"))      # before the limiter
        log["vq"].append(ch.get("vq_ff"))

    def b_extra(t):
        out = list(im_b_extra(t))
        # a voltage source's b_extra row carries -V
        for idx, name in zip(src_idx, ("v_a", "v_b", "v_c")):
            out[idx] -= ch.get(name)
        return out

    print("  IM indirect FOC, closed loop (MixedDomainBlockChain), torque step:")
    print(f"    Tr = {Tr*1e3:.2f} ms, L_σs = {L_sigma_s*1e3:.2f} mH, "
          f"Kp = {KP_I:.2f}, Ki = {KI_I:.0f}, ω_cl = {OMEGA_CL:.0f} rad/s")
    print(f"    magnetise at i_d_ref {I_D_REF} A; i_q_ref 0 → {I_Q_REF:.3f} A at {T_STEP*1e3:.0f} ms")

    res = p.simulate(b, t_end=T_END, dt=DT, switch_fn=lambda t: p.SwitchStateMask(0),
                     step_observer=step_observer, b_extra_fn=b_extra)

    t = np.asarray(log["t"])
    T_em = np.asarray(log["T_em"])
    expected = 1.5 * PP * (L_m * L_m / L_r) * I_D_REF * I_Q_REF
    late = t > T_END - 0.1

    def mean(k):                          # uniform grid: a plain mean is the time average
        return float(np.mean(np.asarray(log[k])[late]))

    after = t >= T_STEP
    t10 = t[after][np.argmax(T_em[after] >= 0.1 * expected)]
    t90 = t[after][np.argmax(T_em[after] >= 0.9 * expected)]
    psi_step = float(np.interp(T_STEP, t, log["psi"]))
    psi_dev = np.max(np.abs(np.asarray(log["psi"])[after] / (L_m * I_D_REF) - 1.0))
    T_e_step = 2.0 * math.pi / (PP * float(np.interp(T_STEP, t, log["omega"]))
                                + I_Q_REF / (Tr * I_D_REF))
    print(f"\n  At the step: |ψ_r| = {psi_step:.3f} Wb (L_m·i_d_ref = {L_m*I_D_REF:.3f})")
    print(f"    T_em rise 10-90 % = {(t90 - t10)*1e3:.2f} ms   "
          f"(first order at ω_cl: {math.log(9)/OMEGA_CL*1e3:.2f} ms)")
    print(f"    T_em at 90 % {(t90 - T_STEP)*1e3:.2f} ms after the step "
          f"(one electrical cycle there: {T_e_step*1e3:.0f} ms)")
    print(f"    |ψ_r| after the step: max deviation {psi_dev*100:.2f} % of L_m·i_d_ref")
    print("\n  KPI (steady-state, last 100 ms):")
    print(f"    i_d        = {mean('i_d'):+.3f} A   (target {I_D_REF})")
    print(f"    i_q        = {mean('i_q'):+.3f} A   (target {I_Q_REF:.3f})")
    print(f"    |ψ_r|      = {mean('psi'):.3f} Wb")
    print(f"    ω_m        = {mean('omega'):.2f} rad/s")
    print(f"    T_em       = {mean('T_em'):+.3f} Nm")
    print(f"    Expected T = {expected:+.3f} Nm (= 1.5·pp·(Lm²/Lr)·i_d_ref·i_q_ref)")
    print(f"    steps      = {res.num_steps():,}")
    vdq = np.hypot(np.asarray(log["vd"]), np.asarray(log["vq"]))
    print(f"    peak |v_dq| = {vdq.max():.1f} V (limit {V_LIMIT:.1f})")


if __name__ == "__main__":
    main()
