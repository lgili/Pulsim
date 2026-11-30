#!/usr/bin/env python3
"""Sensorless IM indirect FOC with a flux-MRAS speed estimator, 10-100 %
rated speed under load.

Plant: the MNA-native squirrel-cage machine
(``CircuitBuilder.add_induction_machine_mna``) with the 4 kW / 400 V /
50 Hz / pp = 2 parameters of ``im_parameters_from_nameplate`` (the same
machine as ``run_im_ifoc_closed_loop.py``). Rated speed here is the
nameplate model's own basis, ω_sync = 157.08 rad/s (T_rated = P/ω_sync =
25.46 Nm). Three ideal voltage sources (no PWM) drive it through 10 mΩ
shunts; the controller reads the shunt drops and the terminal voltages,
nothing else. The speed node and the rotor-flux nodes are read only to
LOG the errors.

Controller (``MixedDomainBlockChain``, built-in blocks + the MRAS block)::

  shunts ── Clarke ── Park(θ_e) ── PI(i_d), PI(i_q) + dq decoupling ── iPark ── iClarke
  terminals ── Clarke ──┐
  shunt i_αβ ───────────┴── FluxMRASObserver ── ω̂_r (electrical)
  ω_src = SignalMux(mode; pp·ω*, ω̂_r)     mode = Comparator(|ω*|; 5 % ± 1 % rated)
  θ_e = ∫ (ω_src + ω_sl) dt,  ω_sl = i_q_ref / (T_r · i_d_ref)
  i_q_ref = SignalMux(mode; I_START, PI(ω*, ω̂_r/pp))

The MRAS estimates the rotor speed; the slip comes from the current model
(ω_sl above), and their sum turns the field. No script block: the MRAS is
pulsim's own block (it runs in Python), the rest are kernel blocks.

Low speed: the MRAS reference model integrates the stator EMF, which
vanishes with the stator frequency; no EMF-based estimator works at
standstill. Its leaky integrator (5 rad/s) also advances ψ_ref by
atan(5/ω_e): 6.8° at the 10 % plateau under load (ω_e ≈ 42 rad/s), which
read as a 3.7 % rated speed error there. The showcase sets
``filter_adaptive_model=True`` (the same filter on the adaptive flux,
the usual remedy), which cancels that phase: 0.30 % at 10 %.

The start is open loop (I-f) and the hand-over sits BELOW the lowest
plateau, so the whole 10-100 % range is sensorless:

* mode 0 (start, and |ω*| below 4 % rated): the field turns at
  pp·ω* + ω_sl with i_q_ref = I_START = 4 A; no speed feedback (the speed
  PI's measured input is ω* itself, so it holds).
* mode 1 (|ω*| above 6 % rated; the comparator's band is 5 % ± 1 %): the
  field turns at ω̂_r + ω_sl and the speed PI on ω̂_r/pp sets i_q_ref.

Sequence: magnetise 0-0.4 s (i_d_ref = 8 A); ω* ramps to 10 % by 0.5 s
(hand-over at 0.460 s, ω* = 6 %); a 50 % rated load (12.73 Nm) from
1.0 s on; plateaus at 25, 50, 75 and 100 % rated (0.1 s ramps at 1.6,
2.2, 2.8, 3.4 s); end 4.0 s.

Measured at dt = 50 µs: speed-estimate error <= 0.834 % rated on every
sensorless sample (<= 0.756 % on the plateau windows, worst at 100 %);
the rotor-flux angle (from the machine's flux nodes) stays within 9.41°
of the commanded d axis (5.98° on the plateau windows); at the hand-over the torque
moves by 31.7 % rated and the speed is within 1 % rated of ω* 53 ms
later. (Inside the unloaded I-f start the MRAS reads within 0.47 %
rated; the drive does not use it, and no test checks it.) At 100 % the commanded-axis error (5.98°)
lowers |ψ_r| to 0.645 Wb (L_m·i_d_ref = 0.699). T_em from the flux
nodes matches T_load + J·dω/dt to 0.2 %.

``test_examples_claims.py`` checks these against bounds from the
motor-observers spec and from physics (its comments).
"""

from __future__ import annotations

import math

import numpy as np

import pulsim as p

P_RATED, V_LL, F_NOM, PP = 4_000.0, 400.0, 50.0, 2
I_D_REF = 8.0
I_START = 4.0
I_Q_MAX = 13.0
R_SH = 0.01
V_LIMIT = math.sqrt(2.0) * V_LL / math.sqrt(3.0)
OMEGA_CL = 2.0 * math.pi * 100.0
W_SP = 2.0 * math.pi * 5.0
DT = 50e-6
T_END = 4.0
T_MAG = 0.4
STEPS = ((0.4, 0.10), (1.6, 0.25), (2.2, 0.50), (2.8, 0.75), (3.4, 1.00))
RAMP = 0.1
LOAD_ON = 1.0
HAND = 0.05
KP_MRAS, KI_MRAS = 200.0, 1.0e4          # ω_n = 100 rad/s, ζ = 1 (sin δ loop)


def main():
    kw = p.im_parameters_from_nameplate(P_rated_W=P_RATED, V_LL_V=V_LL, f_Hz=F_NOM,
                                        pole_pairs=PP)
    diag = kw.pop("_diagnostics")
    W_RATED = diag["omega_sync_rad_s"]
    T_RATED = diag["T_rated_Nm"]
    T_LOAD = 0.5 * T_RATED
    L_s, L_r, L_m, R_s, R_r, J = (kw[k] for k in ("L_s", "L_r", "L_m", "R_s", "R_r", "J"))
    Tr = L_r / R_r
    L_sigma_s = (1.0 - L_m * L_m / (L_s * L_r)) * L_s
    KT = 1.5 * PP * (L_m * L_m / L_r) * I_D_REF
    KP_I = L_sigma_s * OMEGA_CL
    KI_I = KP_I * R_s / L_sigma_s
    KP_W = J * W_SP / KT
    KI_W = KP_W * W_SP / 5.0

    b = p.CircuitBuilder()
    src = []
    for ph in "abc":
        src.append(b.graph.num_branches)
        b.add_voltage_source(f"V{ph}", f"s{ph}", "gnd", 0.0)
        b.add_resistor(f"Rsh_{ph}", f"s{ph}", ph, R_SH)
    b.add_induction_machine_mna("IM", "a", "b", "c", "n", "w", R_s, L_s - L_m, R_r,
                                L_r - L_m, L_m, PP, J)
    b.add_resistor("Rn", "n", "gnd", 1e6)
    b.add_pulse_current_source("T_load", "gnd", "w", 0.0, T_LOAD, LOAD_ON, 10 * T_END)
    src_idx = [b.pool.branch_var_id_for_source(s, b.graph) for s in src]

    xs, ys = [0.0], [0.0]
    for t0, frac in STEPS:
        xs += [t0, t0 + RAMP]
        ys += [ys[-1], frac * W_RATED]
    xs.append(T_END)
    ys.append(ys[-1])

    mras = p.FluxMRASObserver.from_motor(
        p.InductionMotor(R_s_ohm=R_s, L_s_H=L_s, R_r_ohm=R_r, L_r_H=L_r, L_m_H=L_m,
                         pole_pairs=PP, mech=p.Mechanical(J_kgm2=J)),
        Kp_mras=KP_MRAS, Ki_mras=KI_MRAS, filter_adaptive_model=True)

    ch = p.MixedDomainBlockChain()
    for ph in "abc":
        ch.add(f"d{ph}", p.Subtract(), inputs=dict(a=f"s{ph}", b=ph), output=f"d{ph}")
        ch.add(f"i{ph}", p.Gain(k=1.0 / R_SH), inputs=dict(x=f"channel:d{ph}"),
               output=f"i_{ph}")
    ch.add("clarke", p.ClarkeTransform(),
           inputs=dict(a="channel:i_a", b="channel:i_b", c="channel:i_c"),
           output=("i_al", "i_be", "i_0"))
    ch.add("vclarke", p.ClarkeTransform(), inputs=dict(a="a", b="b", c="c"),
           output=("v_al_m", "v_be_m", "v_0m"))
    ch.add("mras", mras,
           inputs=dict(v_alpha="channel:v_al_m", v_beta="channel:v_be_m",
                       i_alpha="channel:i_al", i_beta="channel:i_be", dt="dt"),
           output=("w_hat", "psi_a_hat", "psi_b_hat"))
    ch.add("w_ref", p.LookupTable1D(xs=tuple(xs), ys=tuple(ys)), inputs=dict(x="time"),
           output="w_ref")
    ch.add("w_ref_abs", p.MathBlock(op="abs"), inputs=dict(a="channel:w_ref"),
           output="w_ref_abs")
    ch.add("mode", p.Comparator(threshold=HAND * W_RATED, hysteresis=0.02 * W_RATED),
           inputs=dict(input_value="channel:w_ref_abs"), output="mode")
    ch.add("w_ref_e", p.Gain(k=PP), inputs=dict(x="channel:w_ref"), output="w_ref_e")
    ch.add("w_src", p.SignalMux(),
           inputs=dict(selector="channel:mode", inputs=("channel:w_ref_e", "channel:w_hat")),
           output="w_src")
    ch.add("w_hat_m", p.Gain(k=1.0 / PP), inputs=dict(x="channel:w_hat"), output="w_hat_m")
    ch.add("w_meas", p.SignalMux(),
           inputs=dict(selector="channel:mode", inputs=("channel:w_ref", "channel:w_hat_m")),
           output="w_meas")
    ch.add("pi_w", p.PIController(Kp=KP_W, Ki=KI_W, output_min=-I_Q_MAX,
                                  output_max=I_Q_MAX),
           inputs=dict(setpoint="channel:w_ref", measured="channel:w_meas", dt="dt"),
           output="iq_pi")
    ch.add("iq_ref", p.SignalMux(),
           inputs=dict(selector="channel:mode", inputs=(I_START, "channel:iq_pi")),
           output="iq_ref")
    # no torque current while magnetising
    ch.add("iq_on", p.Comparator(threshold=T_MAG), inputs=dict(input_value="time"),
           output="iq_on")
    ch.add("iq_cmd", p.MathBlock(op="mul"), inputs=dict(a="channel:iq_ref", b="channel:iq_on"),
           output="iq_cmd")
    ch.add("w_sl", p.Gain(k=1.0 / (Tr * I_D_REF)), inputs=dict(x="channel:iq_cmd"),
           output="w_sl")
    ch.add("omega_e", p.Sum(), inputs=dict(inputs=("channel:w_src", "channel:w_sl")),
           output="omega_e")
    ch.add("theta_e", p.Integrator(), inputs=dict(x="channel:omega_e", dt="dt"),
           output="theta_e")
    ch.add("park", p.ParkTransform(),
           inputs=dict(alpha="channel:i_al", beta="channel:i_be", theta="channel:theta_e"),
           output=("i_d", "i_q"))
    for ax, ref in (("d", I_D_REF), ("q", "channel:iq_cmd")):
        ch.add(f"pi_{ax}", p.PIController(Kp=KP_I, Ki=KI_I, output_min=-V_LIMIT,
                                          output_max=V_LIMIT),
               inputs=dict(setpoint=ref, measured=f"channel:i_{ax}", dt="dt"),
               output=f"u_{ax}")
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

    wi = b.node_id_of("w")
    pa, pb = b.node_id_of("IM_psi_ra"), b.node_id_of("IM_psi_rb")
    keys = ("t", "w", "psa", "psb", "w_hat", "w_ref", "mode", "theta_e", "i_d", "i_q",
            "v_d", "v_q", "i_al", "i_be")
    log = {k: [] for k in keys}

    def step_observer(t, x):
        chain_obs(t, x)
        log["t"].append(t)
        log["w"].append(x[wi])
        log["psa"].append(x[pa])
        log["psb"].append(x[pb])
        for k in keys[4:]:
            log[k].append(ch.get(k))

    n = b.pool.state_size(b.graph)

    def b_extra(t):
        out = [0.0] * n
        for idx, name in zip(src_idx, ("v_a", "v_b", "v_c")):
            out[idx] -= ch.get(name)      # a voltage source's row carries -V
        return out

    p.simulate(b, t_end=T_END, dt=DT, switch_fn=lambda t: p.SwitchStateMask(0),
               step_observer=step_observer, b_extra_fn=b_extra)

    L = {k: np.asarray(v) for k, v in log.items()}
    t, w = L["t"], L["w"]
    w_err = np.abs(L["w_hat"] / PP - w) / W_RATED * 100.0
    # field orientation: the commanded d axis against the rotor flux
    flux_err = np.degrees(np.remainder(L["theta_e"] - np.arctan2(L["psb"], L["psa"])
                                       + np.pi, 2 * np.pi) - np.pi)
    psi = np.hypot(L["psa"], L["psb"])
    sl = L["mode"] > 0.5
    print("  IM sensorless indirect FOC (flux MRAS), MixedDomainBlockChain")
    print(f"    rated {W_RATED:.2f} rad/s, {T_RATED:.2f} Nm; load {T_LOAD:.2f} Nm from "
          f"{LOAD_ON} s; hand-over at |ω*| = {HAND*W_RATED:.2f} rad/s")
    t_on = t[np.argmax(sl)]
    T_em = 1.5 * PP * (L_m / L_r) * (L["psa"] * L["i_be"] - L["psb"] * L["i_al"])
    print(f"\n  hand-over I-f -> MRAS at t = {t_on:.4f} s (ω = {np.interp(t_on, t, w):.2f} rad/s)")
    mag = (t >= 0.1) & ~sl                     # I-f, once the flux has built up
    print(f"    I-f window before it: speed-estimate error max {np.max(w_err[mag]):.2f} % "
          f"rated, flux-angle error max {np.max(np.abs(flux_err[mag])):.1f}° (not used)")
    k_t = (t >= t_on - 0.02) & (t < t_on + 0.1)
    T_pre = np.mean(T_em[(t >= t_on - 0.02) & (t < t_on)])
    print(f"    torque around the hand-over: T_em {np.min(T_em[k_t]):+.2f} .. "
          f"{np.max(T_em[k_t]):+.2f} Nm; largest change from the I-f torque "
          f"{np.max(np.abs(T_em[k_t] - T_pre))/T_RATED*100:.1f} % rated")
    bad = (t >= t_on) & (t < LOAD_ON) & (np.abs(w - L["w_ref"]) > 0.01 * W_RATED)
    print(f"    speed within 1 % rated of ω* {(t[bad][-1] - t_on)*1e3:.0f} ms after "
          f"the hand-over")
    print("\n  plateau   ω* rad/s  ω rad/s   speed-est err max   flux-angle err max   |ψ_r| Wb")
    rows = []
    for k, (t0, frac) in enumerate(STEPS):
        t1 = STEPS[k + 1][0] if k + 1 < len(STEPS) else T_END
        # from 0.3 s after the ramp; the 10 % window holds the load step (1.0 s)
        m = (t >= t0 + RAMP + 0.3) & (t < t1)
        rows.append((frac, np.max(w_err[m]), np.max(np.abs(flux_err[m]))))
        print(f"   {frac*100:5.0f} %   {frac*W_RATED:8.2f}  {np.mean(w[m]):8.2f}   "
              f"{np.max(w_err[m]):8.3f} % rated     {np.max(np.abs(flux_err[m])):8.2f}°"
              f"           {np.mean(psi[m]):.4f}")
    print(f"\n  speed-estimate error, plateau windows 10-100 %: max "
          f"{max(r[1] for r in rows):.3f} % rated")
    print(f"  flux-angle error, plateau windows 10-100 %: max "
          f"{max(r[2] for r in rows):.2f}°")
    print(f"  flux-angle error, every sensorless sample: max {np.max(np.abs(flux_err[sl])):.2f}°")
    print(f"  speed-estimate error, every sensorless sample: max {np.max(w_err[sl]):.3f} % rated")
    m = t >= T_END - 0.2
    bal = T_LOAD + J * np.polyfit(t[m], w[m], 1)[0]
    print(f"  100 % plateau, last 200 ms: mean T_em {np.mean(T_em[m]):.3f} Nm; torque balance "
          f"T_load + J·dω/dt = {bal:.3f} Nm (ratio {np.mean(T_em[m])/bal:.5f})")
    print(f"  peak |v_dq| {np.max(np.hypot(L['v_d'], L['v_q'])):.1f} V (limit {V_LIMIT:.1f})")


if __name__ == "__main__":
    main()
